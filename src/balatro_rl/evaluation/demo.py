from .runner import run_episode

def play_demo(agent, env, seed):
    print("=== Demo Run Started ===")
    print(f"seed: {seed}")
    run_episode(agent, env, seed=seed)
    print("=== Run Finished ===")
