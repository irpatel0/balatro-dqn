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

from jackdaw.env import ShapedReward, Transition
from jackdaw.engine.actions import GamePhase

from ..evaluation.training import evaluate_training
from ..action_selection import generate_action
from .buffer import PrioritizedReplayBuffer, ReplayBuffer

#Reward function
REWARD_FN = ShapedReward(
    step_cost=0.000, #cost per step
    shop_step_cost=0.0, #cost per shop step
    blind_beaten=1.0, # 1/8 * Ante * Val
    boss_beaten=1.0, # 1/8 * Ante * Val
    hands_left=0.01, 
    score_progress=0.05, 
    win=0.0,
    loss=0.25,
)
ANTE_3_BOSS_BONUS = 1.0

class DQNTrainer:

    def __init__(self, agent, args):

        #agent, env, and device inits
        self.agent = agent
        self.env = agent.env
        self.device = agent.device

        #args
        self.total_steps = args.total_steps
        self.buffer_size = args.buffer_size
        self.train_buffer = args.train_buffer
        self.n_step = args.n_step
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

        #per args
        self.use_per = args.use_per
        self.per_alpha = args.alpha
        self.per_beta_start = args.beta_start
        self.per_eps = args.per_eps

        #target network
        self.target_net = type(agent.policy_net)().to(self.device)
        self.target_net.load_state_dict(agent.policy_net.state_dict())
        self.target_net.eval()

        #optimizer
        self.optimizer = optim.Adam(agent.policy_net.parameters(), lr=self.learning_rate)

        #replay buffer
        if self.use_per:
            self.replay_buffer = PrioritizedReplayBuffer(
                self.buffer_size, self.batch_size, self.n_step, self.gamma, self.per_alpha, self.per_eps
            )
        else:
            self.replay_buffer = ReplayBuffer(
                self.buffer_size, self.batch_size, self.n_step, self.gamma
            )
        
        self.steps = 0
        self.epsilon = self.epsilon_start
        self.beta = self.per_beta_start
        self.best_eval_win_rate = -1.0

        os.makedirs("outputs/checkpoints", exist_ok=True)
        run_name = args.log_name or "run"
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.log_dir = os.path.join("outputs", "logs", f"{run_name}_{timestamp}")
        self.writer = SummaryWriter(log_dir=self.log_dir)

        if args.test_dqn or getattr(args, "test_seed_dqn", False):
            self.load_checkpoint(
                os.path.join("outputs", "checkpoints", f"{self.save_path}_final.pth")
            )

    def load_checkpoint(self, path):
        print("loading trained model")
        state_dict = torch.load(path, map_location=self.device)
        self.agent.policy_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(state_dict)
        self.agent.policy_net.eval()
        self.epsilon = 0.0

    def save_checkpoint(self, suffix):
        path = os.path.join("outputs", "checkpoints", f"{self.save_path}_{suffix}.pth")
        torch.save(self.agent.policy_net.state_dict(), path)

    def clear_ranking_loss(self, q_values, actions, scores, IS_weights):
        #create a mask that shows which actions would have cleared
        clearing = F.pad(scores >= 1.0, (0, q_values.size(1) - scores.size(1)))
        #find which states had a clear that wasn't taken
        missed_clear = clearing.any(dim=1, keepdim=True) & ~clearing.gather(1, actions)
        #Get the highest Q-value of clearing actions
        best_clear_q = q_values.masked_fill(~clearing, -torch.inf).amax(dim=1, keepdim=True)
        #Get the Q-value of the action actually chosen
        chosen_q = q_values.gather(1, actions)
        #Get the penalty (which is how far the Q-value of the best move was from the Q-value of the chosen action)
        margin = 0.1
        penalties = F.relu(margin + chosen_q - best_clear_q.masked_fill(~missed_clear, torch.inf))
        if IS_weights is not None:
            #Weight the penalties by the importance sampling weights so freq samples don't overpower
            return (IS_weights * penalties).sum() / IS_weights[missed_clear].sum().clamp_min(1e-8)
        else:
            penalties.sum() / missed_clear.sum().clamp_min(1)


    def optimize(self):
        #sample a batch of transitions
        transitions, indices, IS_weights = self.replay_buffer.sample_batch(self.beta)

        #extract the transition vals
        states, actions, rewards, next_states, dones, next_valid_ids, gammas = zip(*transitions)
        state_features = [
            torch.tensor(np.array(values), dtype=torch.float32, device=self.device)
            for values in zip(*states)
        ]
        actions = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_features = [
            torch.tensor(np.array(values), dtype=torch.float32, device=self.device)
            for values in zip(*next_states)
        ]
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)
        has_next_actions = torch.tensor(
            [bool(ids) for ids in next_valid_ids], dtype=torch.float32, device=self.device
        ).unsqueeze(1)
        gammas = torch.tensor(gammas, dtype=torch.float32, device=self.device).unsqueeze(1)
        IS_weights = torch.tensor(IS_weights, dtype=torch.float32, device=self.device).unsqueeze(1)

        #get the models estimation of the Q values at the current state
        q_values = self.agent.policy_net(*state_features)
        current_q = q_values.gather(1, actions)
        with torch.no_grad():
            #get the policy model's estimation of the Q values at the next state
            next_q = self.agent.policy_net(*next_features)

            #mask out the Q values (set to -inf) of any invalid moves at the next state
            for index, valid_ids in enumerate(next_valid_ids):
                if valid_ids:
                    invalid = torch.ones(next_q.shape[1], dtype=torch.bool, device=self.device)
                    invalid[list(valid_ids)] = False
                    next_q[index, invalid] = -torch.inf
                else:
                    next_q[index] = 0

            #get the action with the highest Q-value after masking
            next_actions = next_q.argmax(dim=1, keepdim=True)

            #use the target network to get the Q value for the action picked by policy 
            target_q = self.target_net(*next_features).gather(1, next_actions)
            target_q = target_q * has_next_actions

        #the loss is a combination of standard TD loss + a scaled penalty for choosing non-clearing hands
        #extract the td_errors for the PER
        #Then scale the loss by the importance sampling weights so that frequent samples don't overpower
        target = rewards + gammas * target_q * (1 - dones)
        td_errors = (target - current_q).detach().abs().squeeze(1)
        td_loss = (IS_weights * F.smooth_l1_loss(current_q, target, reduction="none")).mean()

        #penalty for choosing non-clearing hands when clears were available
        ranking_loss = self.clear_ranking_loss(q_values, actions, state_features[-1], IS_weights)

        #total loss
        loss = td_loss + 0.1 * ranking_loss

        if self.steps % 100 == 0:
            self.writer.add_scalar("Training/Clear_Ranking_Loss", ranking_loss.item(), self.steps)
            self.writer.add_scalar("Training/TD_Loss", td_loss.item(), self.steps)
            self.writer.add_scalar("Training/PER_Beta", self.beta, self.steps)
            if self.use_per:
                self.writer.add_scalar("Training/Mean_TD_Error", td_errors.mean().item(), self.steps)

        #loss (clip gradients)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.agent.policy_net.parameters(), 100)
        self.optimizer.step()

        #update the priorities based on how large the td error was
        if self.use_per:
            self.replay_buffer.update_priorities(indices, td_errors.cpu().numpy())

    def update(self, encoded_state, action_id, reward, next_state, next_game, done):

        #encode the state and add to the buffer
        encoded_next_state = self.agent.encoder.encode_observation(next_state, next_game)
        self.replay_buffer.add_transition((
            encoded_state,
            action_id,
            reward,
            encoded_next_state,
            done,
            self.agent.get_valid_action_ids(next_state, next_game),
        ))

        #log metrics at the current decision step
        self.writer.add_scalar("Training/Epsilon", self.epsilon, self.steps)
        self.writer.add_scalar("Training/Reward", reward, self.steps)

        #return if we have not reached the buffer yet
        if self.replay_buffer.length() < self.train_buffer:
            return encoded_next_state

        #optimize every 4 update steps
        if self.steps % 4 == 0:
            self.optimize()

        #update target network w/ policy network
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.agent.policy_net.state_dict())

        #return the encoded state for caching
        return encoded_next_state

    #Log the win rates for the past 100 episodes
    def log_blind_win_rates(self, windows):
        for (ante, blind), values in windows.items():
            if values:
                self.writer.add_scalar(
                    f"Win_Rate/Ante_{ante}/{blind}", sum(values) / len(values), self.steps
                )

    #evaluation
    def evaluate(self):
        rate = evaluate_training(self)
        self.writer.add_scalar("Evaluation/Ante_3_Boss_Win_Rate", rate, self.steps)
        if rate > self.best_eval_win_rate:
            self.best_eval_win_rate = rate
            self.save_checkpoint("best")
        return rate

    def train(self):
        obs, mask, info = self.env.reset()
        print("=== Training Started ===")

        #tracking win-rates over 100 eps, and next eval step
        blind_wins = {
            (ante, blind): False
            for ante in range(1, 4)
            for blind in ("Small", "Big", "Boss")
        }
        windows = {blind: deque(maxlen=500) for blind in blind_wins}
        next_eval_step = self.eval_freq
        cached_encoded_state = None

        progress = tqdm(total=self.total_steps, initial=self.steps, unit="decision")
        while self.steps < self.total_steps:

            phase = info["state"].phase

            #encoding states is expensive, so save a cache if we are still in playing phase
            if phase == GamePhase.SELECTING_HAND:
                encoded_state = cached_encoded_state
                if encoded_state is None:
                    encoded_state = self.agent.encoder.encode_observation(obs, info["game"])
            else:
                encoded_state = None
            cached_encoded_state = None

            #generate an action
            action_id, action = generate_action(self.agent, obs, mask, info, self.epsilon, encoded_state)

            #take that action in the env
            next_obs, terminated, truncated, mask, info = self.env.step(action)
            episode_done = terminated or truncated

            #If we were in the playing phase
            if phase == GamePhase.SELECTING_HAND:
                self.steps += 1

                #update the sliding window of win-rates
                transition = Transition.from_step(action, terminated, truncated, info)
                if transition.blind_beaten:
                    blind = (transition.blind_ante, transition.prev.blind_on_deck)
                    if blind in blind_wins:
                        blind_wins[blind] = True

                #get the reward for the step
                reward = REWARD_FN(transition)
                if transition.boss_beaten and transition.blind_ante == 3:
                    reward += ANTE_3_BOSS_BONUS
                    episode_done = True

                # Keep using the hard-coded actions until we reach the next DQN action
                while not episode_done and info["state"].phase != GamePhase.SELECTING_HAND:
                    _, action = generate_action(self.agent, next_obs, mask, info, self.epsilon, None)
                    next_obs, terminated, truncated, mask, info = self.env.step(action)
                    episode_done = terminated or truncated
                    reward += REWARD_FN(Transition.from_step(action, terminated, truncated, info))

                #update DQN
                cached_encoded_state = self.update(
                    encoded_state,
                    action_id,
                    reward,
                    next_obs,
                    info["game"],
                    episode_done,
                )

                #update epsilon
                self.epsilon = max(self.epsilon_end,self.epsilon - (self.epsilon_start - self.epsilon_end) / self.decay_steps)

                #update beta (beta climbs linearly from start->totalsteps, starting from beta_start to 1)
                #A higher beta means that weights will scale down learning on high prob samples
                #beta = 0, learning is 1:1 with frequency; beta = 1, a high sampled transition is effectively normalized
                if self.use_per:
                    self.beta = min(1.0, self.per_beta_start + (1.0 - self.per_beta_start) * (self.steps / max(1, self.total_steps)))

                #update TDQM
                progress.update(1)

            #if the game ended
            if episode_done:

                #log the win_rates to TensorBoard
                for blind, won in blind_wins.items():
                    windows[blind].append(won)
                self.log_blind_win_rates(windows)

                #If ready, start an eval session
                if self.steps >= next_eval_step:
                    self.evaluate()
                    next_eval_step = self.steps + self.eval_freq

                #reset game, buffer, and wins dict
                obs, mask, info = self.env.reset()
                self.replay_buffer.reset()
                cached_encoded_state = None
                blind_wins = dict.fromkeys(windows, False)

            #otherwise continue
            else:
                obs = next_obs

        progress.close()
        #save the final model
        self.save_checkpoint("final")
