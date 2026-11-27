def add_arguments(parser):
    parser.add_argument('--total_steps', type=int, default=4200000,
                        help='total number of environment steps')
    parser.add_argument('--buffer_size', type=int, default=50000,
                        help='maximum replay buffer size')
    parser.add_argument('--train_buffer', type=int, default=2000,
                        help='minimum replay buffer size before training')
    parser.add_argument('--epsilon_start', type=float, default=1.0,
                        help='initial epsilon for exploration')
    parser.add_argument('--epsilon_end', type=float, default=0.02,
                        help='minimum epsilon for exploration')
    parser.add_argument('--decay_steps', type=int, default=1200000,
                        help='number of playing decisions over which epsilon decays')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='learning rate')
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='discount factor')
    parser.add_argument('--window_size', type=int, default=30,
                        help='number of episodes in the moving reward average')
    parser.add_argument('--save_path', default='model',
                        help='name forcheckpoints')
    parser.add_argument('--log_name', default=None,
                        help='optional TensorBoard run name; a timestamp is appended for uniqueness')
    parser.add_argument('--target_update_freq', type=int, default=2000,
                        help='steps between target network updates')
    parser.add_argument('--eval_freq', type=int, default=250000,
                        help='playing decisions between fixed-seed evaluations')
    parser.add_argument('--eval_episodes', type=int, default=500,
                        help='number of fixed-seed episodes per evaluation')
    return parser

