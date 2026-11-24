import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

from jackdaw.env import BalatroEnvironment, DirectAdapter

from ..agents.dqn import Agent_DQN
from ..envs import make_simulated_env
from ..training.trainer import DQNTrainer
from .runner import run_episode

BLINDS = [(ante, blind) for ante in range(1, 4) for blind in ("Small", "Big", "Boss")]


def evaluate_final(agent, env, episodes=10_000, start_index=0, output=None):
    rows = []
    for offset in range(episodes):
        cleared = {key: False for key in BLINDS}

        def record(transition):
            if transition.blind_beaten:
                key = (transition.blind_ante, transition.prev.blind_on_deck)
                if key in cleared:
                    cleared[key] = True

        seed = f"EVAL_{start_index + offset}"
        run_episode(agent, env, seed, use_shop=False, on_transition=record, stop_after_ante=3)
        rows.append({
            "seed": seed,
            **{f"ante{ante}_{blind.lower()}_cleared": int(cleared[(ante, blind)])
               for ante, blind in BLINDS},
        })

    for ante, blind in BLINDS:
        column = f"ante{ante}_{blind.lower()}_cleared"
        count = sum(row[column] for row in rows)
        print(f"Ante {ante} {blind}: {count}/{episodes} ({count / episodes:.2%})")
    if output:
        output_path = Path(output)
        if not output_path.is_absolute():
            output_path = Path(__file__).resolve().parents[3] / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Per-seed results written to {output_path}")
    return rows


def _make_trainer_args(episodes):
    return SimpleNamespace(
        total_steps=1, buffer_size=1, train_buffer=1, epsilon_start=0.0,
        epsilon_end=0.0, decay_steps=1, batch_size=1, learning_rate=1e-4,
        gamma=0.99, save_path="model", log_name="final_eval",
        target_update_freq=1, eval_freq=1, eval_episodes=episodes,
        test_dqn=False, test_seed_dqn=False,
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate the final DQN checkpoint.")
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--output", default="outputs/evaluations/final_10000.csv")
    args = parser.parse_args()
    env = make_simulated_env()
    agent = Agent_DQN(env)
    trainer = DQNTrainer(agent, _make_trainer_args(args.episodes))
    checkpoint = Path(__file__).resolve().parents[3] / "outputs/checkpoints/model_final.pth"
    trainer.load_checkpoint(checkpoint)
    trainer.writer.close()
    evaluate_final(agent, env, args.episodes, args.start_index, args.output)


if __name__ == "__main__":
    main()
