"""Convert Jackdaw observations into fixed-shape model features."""

import numpy as np
from jackdaw.engine.data import load
from jackdaw.env.observation import NUM_CENTER_KEYS


STATE_CONTEXT_INDICES = (
    13, 14, 18, 19, 20, 234,
    *range(211, 229),
    230, 231,
)
_JOKER_KEYS = sorted(
    key for key, center in load("centers").items()
    if center.get("set") == "Joker"
)
_CENTER_IDS = {
    key: index
    for index, key in enumerate(sorted(load("centers")), start=1)
}
_JOKER_INDEX_BY_CENTER_ID = {
    _CENTER_IDS[key]: index for index, key in enumerate(_JOKER_KEYS)
}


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

        ranks = np.clip(np.rint(cards_arr[:, 0] * 14).astype(np.int64) - 2, 0, 12)
        suits = np.clip(np.rint(cards_arr[:, 1] * 3).astype(np.int64), 0, 3)
        present = (np.abs(cards_arr).sum(axis=-1, keepdims=True) > 0).astype(np.float32)
        rank_onehot = np.eye(13, dtype=np.float32)[ranks] * present
        suit_onehot = np.eye(4, dtype=np.float32)[suits] * present
        debuffs = cards_arr[:, 6:7].astype(np.float32)
        return np.concatenate([rank_onehot, suit_onehot, debuffs], axis=-1).reshape(-1)

    def encode_game(self, global_context):
        return np.asarray(
            global_context[list(STATE_CONTEXT_INDICES)], dtype=np.float32
        )

    def encode_jokers(self, jokers):
        """Return a multi-hot vector for the Joker centers present in the run."""
        joker_arr = np.asarray(jokers, dtype=np.float32)
        if joker_arr.size == 0 and joker_arr.ndim == 1:
            joker_arr = np.zeros((0, 15), dtype=np.float32)
        present = np.zeros(len(_JOKER_KEYS), dtype=np.float32)
        center_ids = np.rint(joker_arr[:, 0] * NUM_CENTER_KEYS).astype(np.int64)
        for center_id in center_ids:
            joker_index = _JOKER_INDEX_BY_CENTER_ID.get(int(center_id))
            if joker_index is not None:
                present[joker_index] = 1.0
        return present

    def encode_observation(self, obs):
        """Return card, game-context, and Joker features for one observation."""
        return (
            self.encode_cards(obs.entities["hand_card"]),
            self.encode_game(obs.global_context),
            self.encode_jokers(obs.entities["joker"]),
        )

    def encode_state(self, obs):
        """Return encoded cards, selected game context, and Joker presence."""
        return self.encode_observation(obs)
