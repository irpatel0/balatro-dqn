from jackdaw.env import FactoredAction
import numpy as np

BUY_CARD = 8
NEXT_ROUND = 6
JOKER_SET = 2 / 9

def shop_heuristic(obs):
    shop_items = obs.entities["shop_item"]
    jokers_owned = len(obs.entities["joker"])

    # Buy ordinary affordable Jokers only while below the cap.
    if jokers_owned < 5:
        for shop_index, item in enumerate(shop_items):

            is_joker = np.isclose(item[1], 2 / 9)
            is_affordable = item[3] == 1
            is_negative = np.isclose(item[5], 1.0)

            if is_joker and is_affordable and not is_negative:
                return FactoredAction(action_type=BUY_CARD, entity_target=shop_index)

    #return shop after viewing all shop items or at max jokers
    return FactoredAction(action_type=NEXT_ROUND)  # leave shop