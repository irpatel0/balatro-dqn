import argparse
import time
from pathlib import Path

from balatro_rl.envs import make_simulated_env, make_live_env
from balatro_rl.evaluation.demo import play_demo
from balatro_rl.evaluation.final import evaluate_final
from balatro_rl.training.agent import Agent_DQN
from balatro_rl.training.train import DQNTrainer


def parse():
    parser = argparse.ArgumentParser(description="DS551/CS525 RL Project4")
    parser.add_argument("--train_dqn", action="store_true", help="train DQN")
    parser.add_argument("--test_dqn", action="store_true", help="evaluate the best checkpoint on fixed seeds")
    parser.add_argument("--demo_seed", help="play one demonstration episode with this seed")
    parser.add_argument("--final_eval_episodes", type=int, default=10_000)
    from args import add_arguments
    return add_arguments(parser).parse_args()


def run(args):
    start_time = time.time()

    if args.train_dqn:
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
        agent.load_checkpoint(Path("outputs/checkpoints") / f"{args.save_path}_best.pth")
        evaluate_final(agent, env, episodes=args.final_eval_episodes)

    if args.demo_seed is not None:
        env = make_live_env()
        agent = Agent_DQN(env)
        agent.load_checkpoint(Path("outputs/checkpoints") / f"{args.save_path}_best.pth")
        play_demo(agent, env, args.demo_seed)

    print("Running time:", time.time() - start_time)


if __name__ == "__main__":
    run(parse())
