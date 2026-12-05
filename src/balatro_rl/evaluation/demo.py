from .runner import run_episode

def play_demo(agent, env, seed):
    print("=== Demo Run Started ===")
    print(f"seed: {seed}")
    run_episode(agent, env, seed=seed, on_transition=None, stop_after_ante=8)
    print("=== Run Finished ===")
