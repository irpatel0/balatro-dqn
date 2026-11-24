import argparse
import time
import sys
from pathlib import Path
import numpy as np

_package_src = str(Path(__file__).resolve().parent / "src")
if _package_src not in sys.path:
    sys.path.insert(0, _package_src)

from balatro_rl.envs import make_live_env, make_simulated_env
from balatro_rl.evaluation import test, find_strong_seed
from balatro_rl.agents.dqn import Agent_DQN
from balatro_rl.training.trainer import DQNTrainer

def parse():
    parser = argparse.ArgumentParser(description="DS551/CS525 RL Project4")
    parser.add_argument('--train_dqn', action='store_true', help='whether train DQN')
    parser.add_argument('--test_dqn', action='store_true', help='whether test DQN')
    parser.add_argument('--test_seed_dqn', action='store_true', help='Find strongest seed for test')
    try:
        from argument import add_arguments
        parser = add_arguments(parser)
    except:
        pass
    args = parser.parse_args()
    return args


def run(args, record_video=False):
    start_time = time.time()

    if args.train_dqn:
        env = make_simulated_env()
        agent = Agent_DQN(env)
        trainer = DQNTrainer(agent, args)
        trainer.train()

    if args.test_dqn:
        render_mode_value = "rgb_array" if record_video else None
        env = make_live_env()
        agent = Agent_DQN(env)
        DQNTrainer(agent, args)
        test(agent, env)

    if args.test_seed_dqn:
            render_mode_value = "rgb_array" if record_video else None
            env = make_simulated_env()
            agent = Agent_DQN(env)
            DQNTrainer(agent, args)
            find_strong_seed(agent, env)

    print('running time:',time.time()-start_time)

if __name__ == '__main__':
    args = parse()
    run(args)

