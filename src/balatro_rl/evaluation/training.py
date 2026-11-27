from .runner import run_episode

def evaluate_training(trainer):
    wins = 0
    for index in range(trainer.eval_episodes):
        wins += run_episode(
            trainer.agent,
            trainer.env,
            seed=f"EVAL-{index}",
        )
    return wins / trainer.eval_episodes
