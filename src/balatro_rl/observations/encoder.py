"""Convert Jackdaw observations into fixed-shape model features."""

import numpy as np


STATE_CONTEXT_INDICES = (
    13, 14, 18, 19, 20, 234,
    *range(211, 229),
    230, 231,
)


class ObservationEncoder:
    """Encode hand cards, selected game context, and owned Jokers."""

    def encode_cards(self, cards, max_cards=8):
        cards_arr = np.array(cards, dtype=np.float32)
        if cards_arr.size == 0 and cards_arr.ndim == 1:
            cards_arr = np.zeros((0, 7), dtype=np.float32)

        num_cards = cards_arr.shape[0]
        if num_cards < max_cards:
            cards_arr = np.pad(
                cards_arr,
                ((0, max_cards - num_cards), (0, 0)),
                mode="constant",
                constant_values=0,
            )
        elif num_cards > max_cards:
            cards_arr = cards_arr[:max_cards]
        return cards_arr

    def encode_game(self, global_context):
        return np.asarray(
            global_context[list(STATE_CONTEXT_INDICES)], dtype=np.float32
        )

    def encode_jokers(self, jokers, max_jokers=5):
        """Pad the environment's numeric Joker features to its five-slot limit."""
        joker_arr = np.asarray(jokers, dtype=np.float32)
        if joker_arr.size == 0 and joker_arr.ndim == 1:
            joker_arr = np.zeros((0, 15), dtype=np.float32)
        if joker_arr.shape[0] < max_jokers:
            joker_arr = np.pad(
                joker_arr,
                ((0, max_jokers - joker_arr.shape[0]), (0, 0)),
                mode="constant",
                constant_values=0,
            )
        elif joker_arr.shape[0] > max_jokers:
            joker_arr = joker_arr[:max_jokers]
        return joker_arr

    def encode_observation(self, obs):
        """Return card, game-context, and Joker features for one observation."""
        return (
            self.encode_cards(obs.entities["hand_card"]),
            self.encode_game(obs.global_context),
            self.encode_jokers(obs.entities["joker"]),
        )

    def encode_state(self, obs):
        """Return the current model inputs, preserving the existing two-value API."""
        return (
            self.encode_cards(obs.entities["hand_card"]),
            self.encode_game(obs.global_context),
        )
