"""Search deterministic seed sequences for promising demonstration runs."""

from .runner import generate_action


def find_strong_seed(agent, env, seed_prefix="DILDO", attempts=10_000):
    best_seed = None
    best_round = -1
    for index in range(attempts):
        seed = f"{seed_prefix}{index}"
        highest_round = 0
        obs, _, info = env.reset(seed=seed)
        terminated = truncated = False
        while not (terminated or truncated):
            highest_round = max(highest_round, round(float(obs.global_context[11]) * 30))
            action = generate_action(agent, obs, use_shop=True)
            obs, terminated, truncated, _, info = env.step(action)
        state = info.get("state")
        if highest_round > best_round:
            best_seed, best_round = seed, highest_round
            print(f"New best round: {best_round} | seed: {best_seed}")
    return best_seed, best_round
