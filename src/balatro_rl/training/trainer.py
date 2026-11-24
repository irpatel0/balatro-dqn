"""Training orchestration and all mutable DQN training state."""

from collections import deque
from datetime import datetime
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from jackdaw.env import FactoredAction, ShapedReward, Transition

REWARD_FN = ShapedReward(
    step_cost=0.000,
    shop_step_cost=0.0,
    blind_beaten=1.0,
    boss_beaten=1.0,
    hands_left=0.01,
    score_progress=0.05,
    win=0.0,
    loss=0.25,
)


class DQNTrainer:
    """Own replay, optimization, schedules, logging, and checkpoints."""

    def __init__(self, agent, args):
        self.agent = agent
        self.env = agent.env
        self.device = agent.device

        self.total_steps = args.total_steps
        self.buffer_size = args.buffer_size
        self.train_buffer = args.train_buffer
        self.epsilon_start = args.epsilon_start
        self.epsilon_end = args.epsilon_end
        self.decay_steps = args.decay_steps
        self.batch_size = args.batch_size
        self.learning_rate = args.learning_rate
        self.gamma = args.gamma
        self.save_path = args.save_path
        self.target_update_freq = args.target_update_freq
        self.eval_freq = args.eval_freq
        self.eval_episodes = args.eval_episodes

        self.target_net = type(agent.policy_net)(
            context_dim=agent.policy_net.context_dim
        ).to(self.device)
        
        self.target_net.load_state_dict(agent.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(agent.policy_net.parameters(), lr=self.learning_rate)
        self.replay_buffer = deque(maxlen=self.buffer_size)
        self.steps = 0
        self.epsilon = self.epsilon_start
        self.best_eval_win_rate = -1.0

        os.makedirs("outputs/checkpoints", exist_ok=True)
        run_name = args.log_name or "run"
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.log_dir = os.path.join("outputs", "logs", f"{run_name}_{timestamp}")
        self.writer = SummaryWriter(log_dir=self.log_dir)

        if args.test_dqn or getattr(args, "test_seed_dqn", False):
            print("loading trained model")
            self.load_checkpoint(
                os.path.join("outputs", "checkpoints", f"{self.save_path}_final.pth")
            )
            self.epsilon = 0.0

    def load_checkpoint(self, path):
        state_dict = torch.load(path, map_location=self.device)
        self.agent.policy_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(state_dict)
        self.agent.policy_net.eval()

    def save_checkpoint(self, suffix):
        path = os.path.join("outputs", "checkpoints", f"{self.save_path}_{suffix}.pth")
        torch.save(self.agent.policy_net.state_dict(), path)
        return path

    def _sample_batch(self):
        return random.sample(self.replay_buffer, self.batch_size)

    def _optimize(self):
        transitions = self._sample_batch()
        states, actions, rewards, next_states, dones, next_valid_ids = zip(*transitions)
        state_cards, state_context = zip(*states)
        next_cards, next_context = zip(*next_states)

        state_cards = torch.tensor(np.array(state_cards), dtype=torch.float32, device=self.device)
        state_context = torch.tensor(np.array(state_context), dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_cards = torch.tensor(np.array(next_cards), dtype=torch.float32, device=self.device)
        next_context = torch.tensor(np.array(next_context), dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)
        has_next_actions = torch.tensor(
            [bool(ids) for ids in next_valid_ids], dtype=torch.float32, device=self.device
        ).unsqueeze(1)

        current_q = self.agent.policy_net(state_cards, state_context).gather(1, actions)
        with torch.no_grad():
            next_q = self.agent.policy_net(next_cards, next_context)
            for index, valid_ids in enumerate(next_valid_ids):
                if valid_ids:
                    invalid = torch.ones(next_q.shape[1], dtype=torch.bool, device=self.device)
                    invalid[list(valid_ids)] = False
                    next_q[index, invalid] = -torch.inf
                else:
                    next_q[index] = 0
            next_actions = next_q.argmax(dim=1, keepdim=True)
            target_q = self.target_net(next_cards, next_context).gather(1, next_actions)
            target_q = target_q * has_next_actions

        target = rewards + self.gamma * target_q * (1 - dones)
        loss = F.smooth_l1_loss(current_q, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.agent.policy_net.parameters(), 100)
        self.optimizer.step()

    def update(self, state, action_id, reward, next_state, done):
        encoded_state = self.agent.encode_state(state)
        encoded_next_state = self.agent.encode_state(next_state)
        self.replay_buffer.append((
            encoded_state,
            action_id,
            reward,
            encoded_next_state,
            done,
            self.agent.get_valid_action_ids(next_state),
        ))
        self.steps += 1
        self.writer.add_scalar("Training/Epsilon", self.epsilon, self.steps)
        self.writer.add_scalar("Training/Reward", reward, self.steps)

        if len(self.replay_buffer) < self.train_buffer:
            return
        if self.steps % 4 == 0:
            self._optimize()
        self.epsilon = max(
            self.epsilon_end,
            self.epsilon - (self.epsilon_start - self.epsilon_end) / self.decay_steps,
        )
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.agent.policy_net.state_dict())

    def log_blind_win_rates(self, windows):
        for name, values in windows.items():
            if values:
                self.writer.add_scalar(
                    f"Win_Rate/{name}", sum(values) / len(values), self.steps
                )

    def evaluate(self):
        from ..evaluation import evaluate

        rate = evaluate(self)
        if rate > self.best_eval_win_rate:
            self.best_eval_win_rate = rate
            self.save_checkpoint("best")
        return rate

    def train(self):
        obs, _, _ = self.env.reset(seed="TRAIN")
        print("=== Run Started ===")

        blind_wins = {name: False for name in ("Small", "Big", "Boss")}
        windows = {name: deque(maxlen=100) for name in blind_wins}
        next_eval_step = self.eval_freq

        for _ in tqdm(range(self.total_steps)):
            phase = obs.global_context[:6]
            phase_idx = int(np.argmax(phase)) if np.any(phase == 1) else -1
            if phase_idx == 0:
                action = FactoredAction(action_type=2)
            elif phase_idx == 2:
                action = FactoredAction(action_type=4)
            elif phase_idx == 3:
                action = FactoredAction(action_type=6)
            elif phase_idx == 1:
                action_id, action = self.agent.make_action(obs, epsilon=self.epsilon)
            else:
                action = FactoredAction(action_type=6)

            next_obs, terminated, truncated, _, info = self.env.step(action)
            if phase_idx == 1:
                transition = Transition.from_step(action, terminated, truncated, info)
                if transition.blind_beaten:
                    blind_name = transition.prev.blind_on_deck
                    if blind_name in blind_wins:
                        blind_wins[blind_name] = True
                reward = REWARD_FN(transition)
                self.update(obs, action_id, reward, next_obs, terminated or truncated)

            if terminated or truncated:
                for name, won in blind_wins.items():
                    windows[name].append(bool(won))
                self.log_blind_win_rates(windows)
                if self.steps >= next_eval_step:
                    self.evaluate()
                    next_eval_step = self.steps + self.eval_freq
                obs, _, _ = self.env.reset()
                blind_wins = {name: False for name in blind_wins}
            else:
                obs = next_obs

        self.save_checkpoint("final")
