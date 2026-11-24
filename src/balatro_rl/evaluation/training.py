"""Periodic fixed-seed evaluation used during training."""

from .runner import run_episode


def evaluate_training(trainer):
    wins = 0
    for index in range(trainer.eval_episodes):
        episode_won = False

        def record(transition):
            nonlocal episode_won
            episode_won = episode_won or transition.boss_beaten

        run_episode(
            trainer.agent,
            trainer.env,
            seed=f"EVAL-{index}",
            use_shop=False,
            on_transition=record,
        )
        wins += episode_won
    return wins / trainer.eval_episodes
