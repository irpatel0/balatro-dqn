import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from balatro_rl.envs import make_simulated_env, make_live_env
from balatro_rl.evaluation.demo import play_demo
from balatro_rl.evaluation.final import evaluate_final
from balatro_rl.evaluation.seed_search import find_strong_seed
from balatro_rl.training.agent import Agent_DQN
from balatro_rl.training.train import DQNTrainer


def parse():
    parser = argparse.ArgumentParser(description="DS551/CS525 RL Project4")
    parser.add_argument("--train_dqn", action="store_true", help="train DQN")
    parser.add_argument("--test_dqn", action="store_true", help="evaluate the final model on 10,000 seeds")
    parser.add_argument("--demo_seed", help="play one demonstration episode with this seed")
    parser.add_argument("--test_seed_dqn", action="store_true", help="search for a strong demonstration seed")
    parser.add_argument("--seed_search_attempts", type=int, default=100_000)
    parser.add_argument("--final_eval_episodes", type=int, default=10_000)
    parser.add_argument("--final_eval_output", default="outputs/evaluations/final_10000.csv")
    from args import add_arguments
    return add_arguments(parser).parse_args()


def run(args):
    start_time = time.time()

    if args.train_dqn:
        if args.train_seed is not None:
            random.seed(args.train_seed)
            np.random.seed(args.train_seed)
            torch.manual_seed(args.train_seed)
        env = make_simulated_env()
        agent = Agent_DQN(env)
        trainer = DQNTrainer(agent, args)
        try:
            trainer.train()
        finally:
            trainer.writer.close()

    if args.test_dqn:
        env = make_simulated_env()
        agent = Agent_DQN(env)
        trainer = DQNTrainer(agent, args)
        trainer.load_checkpoint(Path("outputs/checkpoints") / f"{args.save_path}_final.pth")
        evaluate_final(
            agent,
            env,
            episodes=args.final_eval_episodes,
            output=args.final_eval_output,
        )
        trainer.writer.close()

    if args.demo_seed is not None:
        env = make_live_env()
        agent = Agent_DQN(env)
        trainer = DQNTrainer(agent, args)
        # trainer.load_checkpoint(Path("outputs/checkpoints") / f"{args.save_path}_final.pth")
        trainer.load_checkpoint(Path("outputs/checkpoints/ScoreHead_Boss_best.pth"))
        trainer.writer.close()
        play_demo(agent, env, args.demo_seed)

    if args.test_seed_dqn:
        env = make_simulated_env()
        agent = Agent_DQN(env)
        trainer = DQNTrainer(agent, args)
        trainer.load_checkpoint(Path("outputs/checkpoints") / f"{args.save_path}_final.pth")
        trainer.writer.close()
        find_strong_seed(agent, env, attempts=args.seed_search_attempts)

    print("running time:", time.time() - start_time)


if __name__ == "__main__":
    run(parse())
