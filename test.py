import numpy as np
from jackdaw.env import FactoredAction

def test(agent, env):
    #Handle any init stuff
    obs, mask, info = env.reset(seed="TRAIN")
    print("=== Run Started ===")

    while True:
        game_phase_vec = obs.global_context[:6]
        phase_idx = int(np.argmax(game_phase_vec)) if np.any(game_phase_vec == 1) else -1
        match phase_idx:
            case 0:
                next_obs, terminated, truncated, mask, info = env.step(FactoredAction(action_type=2))
            case 2:
                print("ferda!")
                next_obs, terminated, truncated, mask, info = env.step(FactoredAction(action_type=4))
            case 3:
                next_obs, terminated, truncated, mask, info = env.step(FactoredAction(action_type=6))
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