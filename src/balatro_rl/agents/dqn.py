import random
from itertools import combinations

import numpy as np
import torch

from jackdaw.env import FactoredAction
from ..models.dqn import DQN
from ..observations.encoder import ObservationEncoder, STATE_CONTEXT_INDICES

VALID_MASKS = [
    sum(1 << i for i in combo)
    for k in range(1, 6)
    for combo in combinations(range(8), k)
]

class Agent_DQN:
    """DQN policy: encode observations and choose valid hand actions."""

    def __init__(self, env):
        self.env = env
        self.encoder = ObservationEncoder()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = DQN().to(self.device)
        self.output_dim = 436

    def encode_state(self, obs):
        return self.encoder.encode_state(obs)

    def get_valid_action_ids(self, obs):
        num_masks = len(VALID_MASKS)
        game_phase_vec = obs.global_context[:6]
        phase_idx = int(np.argmax(game_phase_vec)) if np.any(game_phase_vec == 1) else -1
        if phase_idx != 1:
            return []

        hand_size = min(len(obs.entities["hand_card"]), 8)
        available_bits = (1 << hand_size) - 1
        allowed_action_types = [0] if obs.global_context[14] == 0 else [0, 1]
        return [
            action_type * num_masks + mask_idx
            for action_type in allowed_action_types
            for mask_idx, card_mask in enumerate(VALID_MASKS)
            if card_mask & ~available_bits == 0
        ]

    def make_action(self, obs, epsilon=0.0):

        #get a list of all valid actions
        valid_ids = self.get_valid_action_ids(obs)

        #exploration, play a random valid action
        if random.random() < epsilon:
            action_id = int(np.random.choice(valid_ids))

        #exploitation
        else:
            with torch.no_grad():
                #Encode the observation into a contexts
                card_context, game_context, joker_context = self.encode_state(obs)
                card_context = torch.as_tensor(card_context, dtype=torch.float32, device=self.device).unsqueeze(0)
                game_context = torch.as_tensor(game_context, dtype=torch.float32, device=self.device).unsqueeze(0)
                joker_context = torch.as_tensor(joker_context, dtype=torch.float32, device=self.device).unsqueeze(0)

                #obtain the Q-values for each action
                q_values = self.policy_net(card_context, game_context, joker_context)[0]

                #get the action for the max valid Q-value 
                valid_ids_tensor = torch.as_tensor(valid_ids, dtype=torch.long, device=self.device)
                best_valid_idx = q_values[valid_ids_tensor].argmax().item()
                action_id = valid_ids[best_valid_idx]

        #turn the action into a FactoredAction for the env
        num_masks = len(VALID_MASKS)
        action_type = action_id // num_masks
        card_mask = VALID_MASKS[action_id % num_masks]
        card_indices = tuple(i for i in range(8) if card_mask & (1 << i))
        action = FactoredAction(
            action_type=action_type,
            card_target=card_indices,
            entity_target=None,
        )

        return action_id, action
