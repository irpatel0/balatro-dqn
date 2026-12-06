# CS551 Project 4 · Balatro DQN

This project trains a deep Q-network (DQN) to play the roguelike game Balatro. The playing phase is controlled by the trained policy, while a rule-based selection handles shop decisions. Training and evaluation run in the Jackdaw simulator. The agent can play a live game through BalatroBot.

## Agent demo

[Watch the full run (MP4, 4:41)](docs/media/PER_Agent_DEMO10_Red_White.mp4)

## Setup

Run these commands from the repository root using Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = (Resolve-Path src).Path
python main.py --help
```

## Train

```powershell
python main.py --train_dqn --use_per --save_path Agent --log_name Agent
```

Prioritized experience replay (PER) and one-step returns are enabled by default. The default training run is 2 million play or discard decisions. Training saves the checkpoint with the best Ante 3 boss clear rate on fixed evaluation seeds as `outputs/checkpoints/Agent_best.pth` and the final weights as `outputs/checkpoints/Agent_final.pth`.

TensorBoard logs are stored in `outputs/logs/`.

## Evaluate

```powershell
python main.py --test_dqn --save_path Agent --final_eval_episodes 10000
```

Evaluation loads `outputs/checkpoints/Agent_best.pth` and prints clear rates for the Small, Big, and Boss blinds through Ante 3 on evaluation seeds. Train a model or put a compatible checkpoint in `outputs/checkpoints/` before running evaluation or a live demo. Use the same `--save_path` value for training, evaluation, and demos.

## Play a live demo

Install Lovely Injector, Steamodded, and BalatroBot, then launch Balatro with BalatroBot listening at `127.0.0.1:12346`. [BalatroBot installation guide](https://coder.github.io/balatrobot/latest/installation/)

```powershell
python main.py --demo_seed DEMO0 --save_path Agent
```

This starts a seeded Red Deck run at White Stake using `Agent_best.pth`. The demo plays until the game ends or the Ante 8 boss is cleared.
