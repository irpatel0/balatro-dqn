import numpy as np
from jackdaw.bridge import LiveBackend, LiveAdapter
from jackdaw.env import BalatroGymnasiumEnv, BalatroEnvironment 

def run_gym_agent():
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
        action_tbl = env._action_table
        
        if len(valid_actions) == 0:
            print("No valid actions available. Ending run.")
            break

        game = env.unwrapped.game
        current_phase = str(game.phase)
        hand_cards_observation = obs['hand_card']
        print(hand_cards_observation)

        hands_left = game.hands_left
        discards_left = game.discards_left
        chips_scored = game.chips
        print(f"Hands Remaining: {hands_left} | Discards Remaining: {discards_left} | Chips Scored: {chips_scored}")
        
        if current_phase == "blind_select":
            chosen_action = 0
        elif current_phase in ["shop", "round_eval"]:
            chosen_action = 0
        elif current_phase == "selecting_hand":
            #play random hand
            action_idx = np.random.randint(0, len(env._action_table))
            while env._action_table[action_idx].action_type != 0:
                action_idx = np.random.randint(0, len(env._action_table))
            chosen_action = action_idx

            #play first 5 cards
            # for a in valid_actions:
            #     action_obj = env._action_table[a]
            #     # Play the first 5 cards
            #     if action_obj.action_type == 1 and action_obj.card_target == (0, 1, 2, 3, 4):
            #         chosen_action = a
            #         break

        print(f"[Step {step_count}]")

        obs, reward, terminated, truncated, info = env.step(chosen_action)
        done = terminated or truncated or info.get("done", False)

    print("\n=== Game Over ===")
    print(f"Total steps: {step_count}")
    print(f"Won: {info.get('won', False)}")

if __name__ == "__main__":
    run_gym_agent()