import argparse
import time
import numpy as np
from test import test, find_strong_seed
from jackdaw.env import FactoredAction

from jackdaw.bridge import LiveBackend, LiveAdapter
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, BalatroEnvironment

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
        env = env = BalatroEnvironment(
            # adapter_factory=lambda: LiveAdapter(LiveBackend("127.0.0.1", 12346)) #Live gameplay
            adapter_factory= DirectAdapter #simulated gameplay
        )
        from agent_dqn import Agent_DQN
        agent = Agent_DQN(env, args)
        agent.train()

    if args.test_dqn:
        render_mode_value = "rgb_array" if record_video else None
        env = env = BalatroEnvironment(
            adapter_factory=lambda: LiveAdapter(LiveBackend("127.0.0.1", 12346)) #Live gameplay
            #adapter_factory= DirectAdapter #simulated gameplay
        )
        from agent_dqn import Agent_DQN
        agent = Agent_DQN(env, args)
        test(agent, env)

    if args.test_seed_dqn:
            render_mode_value = "rgb_array" if record_video else None
            env = env = BalatroEnvironment(
                # adapter_factory=lambda: LiveAdapter(LiveBackend("127.0.0.1", 12346)) #Live gameplay
                adapter_factory= DirectAdapter #simulated gameplay
            )
            from agent_dqn import Agent_DQN
            agent = Agent_DQN(env, args)
            find_strong_seed(agent, env)

    print('running time:',time.time()-start_time)

if __name__ == '__main__':
    args = parse()
    run(args)

