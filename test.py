import numpy as np
from jackdaw.env import FactoredAction
from agent_shop import shop_heuristic

SEED_SUFFIX = "DILDO"
SEED = "DILDO18477"

def test(agent, env):
    #Handle any init stuff
    obs, mask, info = env.reset(seed=SEED)
    print("=== Run Started ===")
    print(f"seed: {SEED}")

    while True:
        game_phase_vec = obs.global_context[:6]
        phase_idx = int(np.argmax(game_phase_vec)) if np.any(game_phase_vec == 1) else -1
        match phase_idx:
            case 0:
                next_obs, terminated, truncated, mask, info = env.step(FactoredAction(action_type=2))
            case 2:
                next_obs, terminated, truncated, mask, info = env.step(FactoredAction(action_type=4))
            case 3:
                shop_action = shop_heuristic(obs)
                next_obs, terminated, truncated, mask, info = env.step(shop_action)
            case 1:
                #Get the next action based on the current policy
                action_id, action = agent.make_action(obs)
                #Perform that action
                next_obs, terminated, truncated, mask, info = env.step(action)
        #set obs to the new observation
        if terminated or truncated:
            break
        else:
            obs = next_obs


def find_strong_seed(agent, env):
    #Handle any init stuff
        obs, mask, info = env.reset()
        current_seed = info["game"].seed
        print("=== Run Started ===")
        highest_round = 0

        count = 1
        while True:
            game_phase_vec = obs.global_context[:6]
            phase_idx = int(np.argmax(game_phase_vec)) if np.any(game_phase_vec == 1) else -1

            round_reached = round(float(obs.global_context[11]) * 30)
            if round_reached > highest_round:
                highest_round = round_reached
                print(f"New highest round: {highest_round} | seed: {current_seed}")

            match phase_idx:
                case 0:
                    next_obs, terminated, truncated, mask, info = env.step(FactoredAction(action_type=2))
                case 2:
                    next_obs, terminated, truncated, mask, info = env.step(FactoredAction(action_type=4))
                case 3:
                    shop_action = shop_heuristic(obs)
                    next_obs, terminated, truncated, mask, info = env.step(shop_action)
                case 1:
                    #Get the next action based on the current policy
                    action_id, action = agent.make_action(obs)
                    #Perform that action
                    next_obs, terminated, truncated, mask, info = env.step(action)
            #set obs to the new observation
            if terminated or truncated:
                if info["state"].won:
                    print(f"Game won! Seed: {current_seed}")
                obs, mask, info = env.reset(seed=SEED_SUFFIX + str(count))
                count+=1
                current_seed = info["game"].seed
            else:
                obs = next_obs
