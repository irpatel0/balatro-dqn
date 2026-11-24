"""Run one deterministic demonstration episode on a supplied seed."""

from .runner import run_episode


def play_demo(agent, env, seed):
    print("=== Run Started ===")
    print(f"seed: {seed}")
    info = run_episode(agent, env, seed=seed, use_shop=True)
    state = info.get("state")
    print("=== Run Finished ===")
    if state is not None:
        print(f"Won: {state.won}")
    return info
