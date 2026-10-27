#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import random
from tqdm import tqdm
from collections import deque
import numpy as np
import os

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from jackdaw.env import FactoredAction
from itertools import combinations

from dqn_model import DQN
"""
you can import any package and define any extra function as you need
"""

torch.manual_seed(596)
np.random.seed(596)
random.seed(596)

VALID_MASKS = [
    sum(1 << i for i in combo)
    for k in range(1, 6)
    for combo in combinations(range(8), k)
]

class Agent_DQN():
    def __init__(self, env, args):

        self.env = env
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        os.makedirs("checkpoints", exist_ok=True)

        # Hyperparameters
        self.totalSteps = args.total_steps
        self.bufferSize = args.buffer_size
        self.trainBuffer = args.train_buffer
        self.epsilonStart = args.epsilon_start
        self.epsilonEnd = args.epsilon_end
        self.decaySteps = args.decay_steps
        self.batchSize = args.batch_size
        self.learningRate = args.learning_rate
        self.gamma = args.gamma
        self.windowSize = args.window_size
        self.savePth = args.save_path

        #Networks

        self.input_dim = 0
        self.output_dim = 436

        self.policy_net = DQN().to(self.device)
        self.target_net = DQN().to(self.device)

        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.target_update_freq = args.target_update_freq

        #optimizer, buffer, and Tensorboard writer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learningRate)
        self.buffer = deque(maxlen=self.bufferSize)
        self.writer = SummaryWriter(log_dir=f"logs")

        #Set steps to 0 and init epsilon
        self.steps = 0
        self.epsilon = self.epsilonStart

        if args.test_dqn:
            print('loading trained model')
            checkpoint_path = os.path.join(
                "checkpoints", f"{self.savePth}_final.pth"
            )

            state_dict = torch.load(checkpoint_path, map_location=self.device)
            self.policy_net.load_state_dict(state_dict)
            self.policy_net.eval()
            self.epsilon = 0

    def pad_cards(self, cards, max_cards=8):
        cards_arr = np.array(cards, dtype=np.float32)
        
        # Fallback if hand is completely empty and lost its feature dimension
        if cards_arr.size == 0 and cards_arr.ndim == 1:
            cards_arr = np.zeros((0, 7), dtype=np.float32)
            
        num_cards = cards_arr.shape[0]
        if num_cards < max_cards:
            pad_width = ((0, max_cards - num_cards), (0, 0))
            cards_arr = np.pad(cards_arr, pad_width, mode='constant', constant_values=0)
        elif num_cards > max_cards:
            cards_arr = cards_arr[:max_cards]
            
        return cards_arr

    def get_valid_action_ids(self, obs):
        num_masks = len(VALID_MASKS)

        if obs.global_context[14] * 10 == 0:
            allowed_action_types = [0]       # Play only
        else:
            allowed_action_types = [0, 1]    # Play or discard

        return [
            action_type * num_masks + mask_idx
            for action_type in allowed_action_types
            for mask_idx in range(num_masks)
        ]
    
    def make_action(self, obs):
        valid_ids = self.get_valid_action_ids(obs)

        #Take a random action if less than epsilon
        if random.random() < self.epsilon:
            action_id = int(np.random.choice(valid_ids))
        #otherwise use the network to find the action with the highest expected reward
        else:
            with torch.no_grad():
                #extract obs info
                padded_cards = self.pad_cards(obs.entities["hand_card"])
                cards = torch.as_tensor(padded_cards, dtype=torch.float32, device=self.device).unsqueeze(0)
                Q_vals = self.policy_net(cards)[0]

                valid_ids_tensor = torch.as_tensor(
                    valid_ids,
                    dtype=torch.long,
                    device=self.device
                )

                best_valid_idx = Q_vals[valid_ids_tensor].argmax().item()
                action_id = valid_ids[best_valid_idx]

        num_masks = len(VALID_MASKS)
        action_type = action_id // num_masks  # 0 = play, 1 = discard
        card_mask = VALID_MASKS[action_id % num_masks]

        card_indices = tuple(
            i for i in range(8)
            if card_mask & (1 << i)
        )

        action = FactoredAction(
            action_type=action_type,
            card_target=card_indices,
            entity_target=None,
        )

        return action_id, action

    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        
    def sampleBuffer(self):
        return random.sample(self.buffer, self.batchSize)

    def optim(self):
                #Get a random batch of experiences from our buffer
                transitions = self.sampleBuffer()
                batch_state, batch_action, batch_reward, batch_next_state, batch_done = zip(*transitions)
    
                batch_state = torch.tensor(np.array(batch_state), dtype=torch.float32).to(self.device)
                batch_action = torch.tensor(batch_action, dtype=torch.int64).unsqueeze(1).to(self.device)
                batch_reward = torch.tensor(batch_reward, dtype=torch.float32).unsqueeze(1).to(self.device)
                batch_next_state = torch.tensor(np.array(batch_next_state), dtype=torch.float32).to(self.device)
                batch_done = torch.tensor(batch_done, dtype=torch.float32).unsqueeze(1).to(self.device)
    
                #Guess what the expected Q(s, a) is
                policy_Q_guess = self.policy_net(batch_state).gather(1, batch_action)
                with torch.no_grad():
                    #Get argmax a of Q_hat(s, a)
                    next_actions = self.policy_net(batch_next_state).argmax(dim=1, keepdim=True)
                    
                    #Using the action from the online model, get the expected Q(s', a') from the target 
                    target_Q_guess = self.target_net(batch_next_state).gather(1, next_actions)
    
                target_update = batch_reward + (self.gamma * target_Q_guess * (1 - batch_done))
                
                #MAE for loss > 1, MSE for loss < 1
                loss = F.smooth_l1_loss(policy_Q_guess, target_update)
    
                #gradient descent with clipping
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
                self.optimizer.step()

    def update(self, state, action_id, reward, next_state, done):

        #add the experience to the buffer & increment step count
        cards = self.pad_cards(state.entities['hand_card'])
        next_cards = self.pad_cards(next_state.entities['hand_card'])
        self.push(cards, action_id, reward, next_cards, done)
        self.steps += 1

        #Don't start training until we have collected enough experiences
        if len(self.buffer) < self.trainBuffer:
            return

        #Realistically we don't need to do grad descent every step, we limit it to every 4 steps
        if self.steps % 4 == 0:
            self.optim()

        #set the new epsilon
        self.epsilon -= (self.epsilonStart - self.epsilonEnd) / self.decaySteps
        self.epsilon = max(self.epsilonEnd, self.epsilon)

        #update the target net to match the policy net every [target_update_freq] steps
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def train(self):
        #Handle any init stuff
        obs, mask, info = self.env.reset(seed="TRAIN")
        print("=== Run Started ===")

        #for each step
        for step in tqdm(range(self.totalSteps)):

            #change our action policy based on the game phase
            #0: blind selection
            #1: playing
            #2: round eval
            #3: shop
            #4: booster pack (not in use)
            #5: game over
            game_phase_vec = obs.global_context[:6]
            phase_idx = int(np.argmax(game_phase_vec)) if np.any(game_phase_vec == 1) else -1
            match phase_idx:
                case 0:
                    next_obs, terminated, truncated, mask, info = self.env.step(FactoredAction(action_type=2))
                case 2:
                    print("ferda!")
                    next_obs, terminated, truncated, mask, info = self.env.step(FactoredAction(action_type=4))
                case 3:
                    next_obs, terminated, truncated, mask, info = self.env.step(FactoredAction(action_type=6))
                case 1:
                    #Get the next action based on the current policy
                    action_id, action = self.make_action(obs)
                    #Perform that action
                    next_obs, terminated, truncated, mask, info = self.env.step(action)
                    #update the policy
                    progress_before = float(obs.global_context[20])
                    progress_after = float(next_obs.global_context[20])
                    reward = progress_after - progress_before
                    self.update(obs, action_id, reward, next_obs, terminated)
            #set obs to the new observation
            if terminated or truncated:
                obs, mask, info = self.env.reset(seed="TRAIN")
            else:
                obs = next_obs

        torch.save(
            self.policy_net.state_dict(),
            f"checkpoints/{self.savePth}_final.pth",
        )