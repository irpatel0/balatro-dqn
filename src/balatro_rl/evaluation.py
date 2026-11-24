"""Evaluate model_best.pth on EVAL seeds through the Ante 3 boss blind.

Run from the project directory with the project's virtual environment active:
    python scripts/evaluate.py

The default run evaluates EVAL_0 through EVAL_9999 both without and with the
project's shop heuristic. Results are summarized in the terminal and written
per episode to outputs/evaluations/ante1_to_3_eval_10000.csv.
"""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .agents.dqn import Agent_DQN
from .agents.shop import shop_heuristic
from .training.trainer import DQNTrainer
from jackdaw.env import BalatroEnvironment, DirectAdapter, FactoredAction, Transition


BLINDS = [(ante, blind) for ante in range(1, 4) for blind in ("Small", "Big", "Boss")]
SEED_SUFFIX = "DILDO"
SEED = "DILDO18477"


def phase_index(obs):
    phase = obs.global_context[:6]
    return int(phase.argmax()) if (phase == 1).any() else -1


def play_episode(agent, env, seed, use_shop):
    obs, _, info = env.reset(seed=seed)
    cleared = {key: False for key in BLINDS}
    terminated = truncated = False

    while not (terminated or truncated):
        phase = phase_index(obs)
        if phase == 0:  # blind selection
            action = FactoredAction(action_type=2)
        elif phase == 2:  # round evaluation
            action = FactoredAction(action_type=4)
        elif phase == 3:  # shop
            action = shop_heuristic(obs) if use_shop else FactoredAction(action_type=6)
        elif phase == 1:  # playing a hand
            _, action = agent.make_action(obs)
        else:
            action = FactoredAction(action_type=6)

        next_obs, terminated, truncated, _, info = env.step(action)
        transition = Transition.from_step(action, terminated, truncated, info)
        if transition.blind_beaten:
            key = (transition.blind_ante, transition.prev.blind_on_deck)
            if key in cleared:
                cleared[key] = True

        obs = next_obs
        state = info.get("state")
        # Ante increments immediately after its boss blind is cleared.
        if state is not None and state.ante > 3:
            break

    return cleared


def evaluate(trainer):
    agent = trainer.agent
    was_training = agent.policy_net.training
    agent.policy_net.eval()
    wins = 0
    for seed in range(trainer.eval_episodes):
        obs, mask, info = trainer.env.reset(seed=f"EVAL-{seed}")
        terminated = truncated = False
        episode_won = False
        while not (terminated or truncated):
            phase = obs.global_context[:6]
            phase_idx = int(np.argmax(phase)) if np.any(phase == 1) else -1
            if phase_idx == 1:
                _, action = agent.make_action(obs, epsilon=0.0)
            else:
                action = FactoredAction(action_type={0: 2, 2: 4, 3: 6}.get(phase_idx, 6))
            obs, terminated, truncated, mask, info = trainer.env.step(action)
            transition = Transition.from_step(action, terminated, truncated, info)
            episode_won = episode_won or transition.boss_beaten
        wins += episode_won
    rate = wins / trainer.eval_episodes
    trainer.writer.add_scalar("Evaluation/Win_Rate", rate, trainer.steps)
    if was_training:
        agent.policy_net.train()
    return rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument(
        "--output", default="outputs/evaluations/ante1_to_3_eval_10000.csv"
    )
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[2]
    checkpoint = project_dir / "outputs" / "checkpoints" / "model_best.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    env = BalatroEnvironment(adapter_factory=DirectAdapter)
    trainer_args = SimpleNamespace(
        total_steps=1, buffer_size=50_000, train_buffer=2_000,
        epsilon_start=1.0, epsilon_end=0.02, decay_steps=600_000,
        batch_size=64, learning_rate=1e-4, gamma=0.99, window_size=30,
        save_path="model", log_name="ante1_to_3_eval",
        target_update_freq=2_000, eval_freq=200_000, eval_episodes=20,
        test_dqn=False, test_seed_dqn=False,
    )
    agent = Agent_DQN(env)
    trainer = DQNTrainer(agent, trainer_args)
    trainer.writer.close()
    trainer.load_checkpoint(checkpoint)
    agent.policy_net.eval()

    rows = []
    modes = (("without_shop", False), ("with_shop", True))
    for mode, use_shop in modes:
        counts = {key: 0 for key in BLINDS}
        for offset in range(args.episodes):
            index = args.start_index + offset
            seed = f"EVAL_{index}"
            result = play_episode(agent, env, seed, use_shop)
            counts = {key: counts[key] + int(result[key]) for key in BLINDS}
            rows.append({
                "mode": mode,
                "seed": seed,
                **{f"ante{ante}_{blind.lower()}_cleared": int(result[(ante, blind)])
                   for ante, blind in BLINDS},
            })
            if (offset + 1) % 1_000 == 0:
                print(f"{mode}: {offset + 1}/{args.episodes} episodes complete")

        print(f"\n{mode} clearance rates (denominator: {args.episodes} episodes)")
        for ante, blind in BLINDS:
            count = counts[(ante, blind)]
            print(f"  Ante {ante} {blind}: {count}/{args.episodes} ({count / args.episodes:.2%})")

    output = Path(args.output)
    if not output.is_absolute():
        output = project_dir / output
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nPer-seed results written to {output}")


if __name__ == "__main__":
    main()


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
