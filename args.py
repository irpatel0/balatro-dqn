import argparse

def add_arguments(parser):
    parser.add_argument('--total_steps', type=int, default=5000000,
                        help='total number of DQN play or discard decisions')
    
    parser.add_argument('--buffer_size', type=int, default=50000,
                        help='maximum replay buffer size')
    
    parser.add_argument('--train_buffer', type=int, default=5000,
                        help='minimum replay buffer size before training')
    
    parser.add_argument('--epsilon_start', type=float, default=1,
                        help='initial epsilon for exploration')
    
    parser.add_argument('--epsilon_end', type=float, default=0.05,
                        help='minimum epsilon for exploration')
    
    parser.add_argument('--decay_steps', type=int, default=250000,
                        help='number of playing decisions over which epsilon decays')

    parser.add_argument('--batch_size', type=int, default=64,
                        help='batch size')
    
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='learning rate')
    
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='discount factor')

    parser.add_argument('--n_step', type=int, default=3,
                        help='number of play or discard decisions in a TD return')

    parser.add_argument('--use_per', type=argparse.BooleanOptionalAction, default=True,
                        help='use prioritized experience replay')

    parser.add_argument('--alpha', type=float, default=0.6,
                            help='alpha for prioritized experience replay')

    parser.add_argument('--beta_start', type=float, default=0.4,
                                help='start beta for prioritized experience replay')

    parser.add_argument('--per_eps', type=float, default=1e-6,
                                help='floor for prioritized experience replay')

    parser.add_argument('--train_seed', type=int,
                        help='seed model initialization, exploration, replay, and training games')
    
    parser.add_argument('--window_size', type=int, default=500,
                        help='number of episodes in the moving reward average')
    
    parser.add_argument('--save_path', default='ScoreHead_Boss2',
                        help='name for checkpoints')
    
    parser.add_argument('--log_name', default='ScoreHead_Boss2',
                        help='optional TensorBoard run name; a timestamp is appended for uniqueness')
    
    parser.add_argument('--target_update_freq', type=int, default=2000,
                        help='steps between target network updates')
    
    parser.add_argument('--eval_freq', type=int, default=100000,
                        help='playing decisions between fixed-seed evaluations')
    
    parser.add_argument('--eval_episodes', type=int, default=1000,
                        help='number of fixed-seed episodes per evaluation')
    return parser

