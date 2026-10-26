import numpy as np
from jackdaw.bridge import LiveBackend, LiveAdapter
from jackdaw.env import BalatroGymnasiumEnv 

def run_gym_agent():
    # Pass the adapter_factory directly to BalatroGymnasiumEnv
    env = BalatroGymnasiumEnv(
        adapter_factory=lambda: LiveAdapter(LiveBackend("127.0.0.1", 12346))
    )
    
    obs, info = env.reset()

    step_count = 0
    done = False
    print("=== Run Started ===")

    while not done:
        step_count += 1
        
        mask = env.action_masks()
        valid_actions = np.where(mask)[0]
        
        if len(valid_actions) == 0:
            print("No valid actions available. Ending run.")
            break
            
        chosen_action = valid_actions[0]
        chosen_meaning = "Unknown Action"

        # Search the valid actions for the specific moves we want to make
        for a in valid_actions:
            meaning = ""
            if hasattr(env, "get_action_meaning"):
                meaning = str(env.get_action_meaning(a))
            elif hasattr(env, "decode_action"):
                meaning = str(env.decode_action(a))
            # Access the core environment underlying the Gym wrapper
            elif hasattr(env.unwrapped, "decode_action"):
                meaning = str(env.unwrapped.decode_action(a))
                
            meaning_lower = meaning.lower()

            # 1. Progress through menus (Home screen, Blind Selection, Shop)
            if any(keyword in meaning_lower for keyword in ["start", "select", "choose", "next"]):
                chosen_action = a
                chosen_meaning = meaning
                break
                
            # 2. In-game: Look for an action that specifically plays a card
            if "play" in meaning_lower and "discard" not in meaning_lower:
                chosen_action = a
                chosen_meaning = meaning
                break
                
        print(f"[Step {step_count}] Executing: {chosen_meaning} (Index: {chosen_action})")

        obs, reward, terminated, truncated, info = env.step(chosen_action)
        done = terminated or truncated or info.get("done", False)

    print("\n=== Game Over ===")
    print(f"Total steps: {step_count}")
    print(f"Won: {info.get('won', False)}")

if __name__ == "__main__":
    run_gym_agent()