import random
from itertools import combinations

import numpy as np
import torch

from jackdaw.env import FactoredAction
from .DQN import DQN
from .encoder import ObservationEncoder

#Turns each valid action into a 8-bit int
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

    def load_checkpoint(self, path):
        print("Loading trained model")
        state_dict = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(state_dict)
        self.policy_net.eval()

    def get_valid_action_ids(self, obs, game):
        num_masks = len(VALID_MASKS)

        #Return an empty list if we are not in a playing phase
        game_phase_vec = obs.global_context[:6]
        phase_idx = int(np.argmax(game_phase_vec)) if np.any(game_phase_vec == 1) else -1
        if phase_idx != 1:
            return []

        #makes a bit-mask based on the slots with cards
        hand_size = min(len(obs.entities["hand_card"]), 8)
        available_bits = (1 << hand_size) - 1

        #The cerulean bell boss forces a card to be selected, so get that cards index; otherwise None
        forced_index = next(
                        (index for index, card in enumerate(game.hand)
                        if card.ability.get("forced_selection")),
                        None)

        #Allow both plays and discards if we have discards, otherwise only plays
        allowed_action_types = [0] if obs.global_context[14] == 0 else [0, 1]

        #Get a full list of all the action IDs that are allowed
        return [
            action_type * num_masks + mask_idx
            for action_type in allowed_action_types
            for mask_idx, card_mask in enumerate(VALID_MASKS)
            if card_mask & ~available_bits == 0
            and (forced_index is None or card_mask & (1 << forced_index))
        ]


    #Given an action_id, turn it into a FactoredAction for the env
    def playing_action(self, action_id):
        action_type, mask_index = divmod(action_id, len(VALID_MASKS))
        card_mask = VALID_MASKS[mask_index]
        return FactoredAction(
            action_type=action_type,
            card_target=tuple(i for i in range(8) if card_mask & (1 << i)),
            entity_target=None,
        )

    #Gather Q-values
    def playing_q_values(self, encoded_state):
        features = [
            torch.as_tensor(feature, dtype=torch.float32, device=self.device).unsqueeze(0)
            for feature in encoded_state
        ]
        with torch.no_grad():
            Q_vals = self.policy_net(*features)[0]
        return Q_vals

    
    def make_playing_action(self, obs, game, epsilon, encoded_state=None):
        #get a list of all valid actions
        valid_ids = self.get_valid_action_ids(obs, game)

        #exploration, play a random valid action
        if random.random() < epsilon:
            action_id = int(np.random.choice(valid_ids))

        #exploitation, get the action ID with the highest Q-value, and transform that into a playing action
        else:
            if encoded_state is None:
                encoded_state = self.encoder.encode_observation(obs, game)
            q_values = self.playing_q_values(encoded_state)
            valid_ids_tensor = torch.as_tensor(valid_ids, dtype=torch.long, device=self.device)
            best_valid_idx = q_values[valid_ids_tensor].argmax().item()
            action_id = valid_ids[best_valid_idx]

        return action_id, self.playing_action(action_id)
