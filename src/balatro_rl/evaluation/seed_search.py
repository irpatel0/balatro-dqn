from ..action_selection import generate_action

def find_strong_seed(agent, env, seed_prefix="DEMO", attempts=10_000):
    best_seed = None
    best_round = -1
    for index in range(attempts):
        seed = f"{seed_prefix}{index}"
        highest_round = 0
        obs, mask, info = env.reset(seed=seed)
        terminated = truncated = False
        while not (terminated or truncated):
            highest_round = max(highest_round, round(float(obs.global_context[11]) * 30))
            _, action = generate_action(agent, obs, mask, info, epsilon=0, encoded_state=None)
            obs, terminated, truncated, mask, info = env.step(action)
        if highest_round > best_round:
            best_seed, best_round = seed, highest_round
            print(f"New best round: {best_round} | seed: {best_seed}")
    return best_seed, best_round
