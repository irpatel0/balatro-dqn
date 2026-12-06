from itertools import combinations
import numpy as np
from jackdaw.core import IllegalActionError
from jackdaw.engine.data import load
from jackdaw.engine.actions import GamePhase
from jackdaw.env.game_interface import game_state
from jackdaw.env.observation import NUM_CENTER_KEYS


STATE_CONTEXT_INDICES = (
    13, 14, 18, 19, 20, 234, #hands left, discards left, blind score, curr score, progress, urgency
    *range(211, 229), #hand-type indicators, flush/straight prox
    230, 231, #flush/stright drawouts
)

BOSS_INDEX = {key: i for i, key in enumerate(sorted(
    key for key, blind in load("blinds").items() if blind.get("boss")
))}

JOKER_KEYS = sorted(
    key for key, center in load("centers").items()
    if center.get("set") == "Joker"
)
CENTER_IDS = {
    key: index
    for index, key in enumerate(sorted(load("centers")), start=1)
}
JOKER_INDEX_CENTER_ID = {
    CENTER_IDS[key]: index for index, key in enumerate(JOKER_KEYS)
}

class ObservationEncoder:

    def encode_cards(self, cards, max_cards=8):

        #Turns cards into an array of (num_cards, features=7)
        cards_arr = np.array(cards, dtype=np.float32)
        if cards_arr.size == 0 and cards_arr.ndim == 1:
            cards_arr = np.zeros((0, 7), dtype=np.float32)

        #Add padding cards if less than 8 cards
        #Slice off any cards above 8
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

        #Turn the normalized values of the cards into their unnormalized form
        ranks = np.clip(np.rint(cards_arr[:, 0] * 14).astype(np.int64) - 2, 0, 12)
        suits = np.clip(np.rint(cards_arr[:, 1] * 3).astype(np.int64), 0, 3)
        #Check which cards are present to differentiate between a padding card and a 2 of spades
        present = (np.abs(cards_arr).sum(axis=-1, keepdims=True) > 0).astype(np.float32)
        #Turn each of the ranks and suits into one-hot encodings
        rank_onehot = np.eye(13, dtype=np.float32)[ranks] * present
        suit_onehot = np.eye(4, dtype=np.float32)[suits] * present
        #Mark if the card is debuffed
        debuffs = cards_arr[:, 6:7].astype(np.float32)
        #Return a flattened vector of length 144
        return np.concatenate([rank_onehot, suit_onehot, debuffs], axis=-1).reshape(-1)

    def encode_game(self, global_context, game):
        #game context
        context = np.asarray(global_context[list(STATE_CONTEXT_INDICES)], dtype=np.float32)
        #zero array for the boss context
        boss_context = np.zeros(len(BOSS_INDEX) + 1, dtype=np.float32)
        #Get the current boss index and set the one-hot encoding
        snapshot = game.to_dict()
        scheduled = snapshot["round_resets"]["blind_choices"]["Boss"]
        boss_context[BOSS_INDEX[scheduled]] = 1.0
        #If we are currently in the boss, mark it
        if game.phase == GamePhase.SELECTING_HAND and snapshot["blind"]["key"] == scheduled:
            boss_context[-1] = True
        return np.concatenate((context, boss_context))

    def encode_jokers(self, jokers):
        #get a list of the Jokers currently held
        joker_arr = np.asarray(jokers, dtype=np.float32)
        if joker_arr.size == 0 and joker_arr.ndim == 1:
            joker_arr = np.zeros((0, 15), dtype=np.float32)
        #Creates an array of length 150, 1 for each Joker
        present = np.zeros(len(JOKER_KEYS), dtype=np.float32)
        #Turn the normalized IDs into integer IDs
        center_ids = np.rint(joker_arr[:, 0] * NUM_CENTER_KEYS).astype(np.int64)
        #If the Joker is present, mark it
        for center_id in center_ids:
            joker_index = JOKER_INDEX_CENTER_ID.get(int(center_id))
            if joker_index is not None:
                present[joker_index] = 1.0
        #return the vector of present Jokers
        return present

    def encode_scores(self, game):
        #store the scores for all 218 moves
        scores = np.zeros(218, dtype=np.float32)
        hand_size = min(len(game.hand), 8)
        score_index = 0

        #add the score of the hand to the corresponding index
        for size in range(1, 6):
            for combo in combinations(range(8), size):
                if combo[-1] < hand_size:
                    try:
                        scores[score_index] = game.preview_play(combo).total
                    except IllegalActionError:
                        pass
                score_index += 1

        #normalize the score to the remaining chips in the hand
        state = game_state(game)
        remaining = max(1, state.blind_chips - state.chips)
        norm_score = np.clip(np.log1p(scores) / np.log1p(np.float32(remaining)), 0, 2)
        return norm_score

    #Turn the state observation into an encoded state
    def encode_observation(self, obs, game):
        return (
            self.encode_cards(obs.entities["hand_card"]),
            self.encode_game(obs.global_context, game),
            self.encode_jokers(obs.entities["joker"]),
            self.encode_scores(game),
        )
