from jackdaw.env import FactoredAction
from jackdaw.engine.actions import GamePhase

from .training.shop import choose_action

def generate_action(agent, obs, mask, info, epsilon, encoded_state):
        phase = info["state"].phase
        action_id = None
        action = None
        match phase:
            case GamePhase.BLIND_SELECT:
                action = FactoredAction(action_type=2)
            case GamePhase.ROUND_EVAL:
                action = FactoredAction(action_type=4)
            case GamePhase.SHOP | GamePhase.PACK_OPENING :
                action = choose_action(info["game"], mask)
            case GamePhase.SELECTING_HAND:
                if encoded_state == None:
                     encoded_state = agent.encoder.encode_observation(obs, info["game"])
                action_id, action = agent.make_playing_action(
                    obs, info["game"], epsilon, encoded_state)
            case _:
                action = FactoredAction(action_type=6)

        return action_id, action