from jackdaw.env import FactoredAction
import numpy as np

BUY_CARD = 8
NEXT_ROUND = 6
JOKER_SET = 2 / 9

def shop_heuristic(obs):
    shop_items = obs.entities["shop_item"]
    jokers_owned = len(obs.entities["joker"])

    if jokers_owned < 5:
        for shop_index, item in enumerate(shop_items):
            is_joker = np.isclose(item[1], 2 / 9)
            is_affordable = item[3] == 1

            if is_joker and is_affordable:
                return FactoredAction(action_type=8, entity_target=shop_index)

    return FactoredAction(action_type=6)  # leave shop