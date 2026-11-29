import random
from itertools import combinations

import numpy as np
import torch

from jackdaw.env import FactoredAction
from .DQN import DQN
from .encoder import ObservationEncoder

VALID_MASKS = [
    sum(1 << i for i in combo)
    for k in range(1, 6)
    for combo in combinations(range(8), k)
]

class Agent_DQN:

    def __init__(self, env=None):
        self.env = env
        self.encoder = ObservationEncoder()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = DQN().to(self.device)

    def get_valid_action_ids(self, obs, game=None):
        num_masks = len(VALID_MASKS)
        game_phase_vec = obs.global_context[:6]
        phase_idx = int(np.argmax(game_phase_vec)) if np.any(game_phase_vec == 1) else -1
        if phase_idx != 1:
            return []

        hand_size = min(len(obs.entities["hand_card"]), 8)
        available_bits = (1 << hand_size) - 1
        forced_index = None
        if game is not None:
            forced_index = next(
                (index for index, card in enumerate(game.hand)
                 if card.ability.get("forced_selection")),
                None,
            )
        allowed_action_types = [0] if obs.global_context[14] == 0 else [0, 1]
        return [
            action_type * num_masks + mask_idx
            for action_type in allowed_action_types
            for mask_idx, card_mask in enumerate(VALID_MASKS)
            if card_mask & ~available_bits == 0
            and (forced_index is None or card_mask & (1 << forced_index))
        ]

    def make_playing_action(self, obs, game, epsilon, encoded_state=None):
        #get a list of all valid actions
        valid_ids = self.get_valid_action_ids(obs, game)

        #exploration, play a random valid action
        if random.random() < epsilon:
            action_id = int(np.random.choice(valid_ids))

        #exploitation
        else:
            with torch.no_grad():
                #Encode the observation into a contexts
                if encoded_state is None:
                    encoded_state = self.encoder.encode_observation(obs, game)
                
                features = [
                    torch.as_tensor(feature, dtype=torch.float32, device=self.device).unsqueeze(0)
                    for feature in encoded_state
                ]

                #obtain the Q-values for each action
                q_values = self.policy_net(*features)[0]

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
