"""Shared phase handling and episode execution for evaluation workflows."""

from jackdaw.env import FactoredAction, Transition

from ..training.shop import shop_heuristic


def generate_action(
    agent,
    obs,
    epsilon=0.0,
    return_action_id=False,
    game=None,
):
    phase = obs.global_context[:6]
    phase_idx = int(phase.argmax()) if (phase == 1).any() else -1
    if phase_idx == 0:
        action = FactoredAction(action_type=2)
    elif phase_idx == 1:
        action_id, action = agent.make_action(obs, game=game, epsilon=epsilon)
        return (action_id, action) if return_action_id else action
    elif phase_idx == 2:
        action = FactoredAction(action_type=4)
    elif phase_idx == 3:
        action = shop_heuristic(obs)
    else:
        action = FactoredAction(action_type=6)
    return (None, action) if return_action_id else action


#Return whether the run cleared the Ante 3 boss
def run_episode(agent, env, seed, on_transition=None, stop_after_ante=3):
    obs, _, info = env.reset(seed=seed)
    terminated = truncated = False
    cleared_ante3_boss = False
    while not (terminated or truncated):
        action = generate_action(agent, obs, game=info.get("game"))
        obs, terminated, truncated, _, info = env.step(action)
        transition = Transition.from_step(action, terminated, truncated, info)
        if on_transition is not None:
            on_transition(transition)
        if transition.boss_beaten and transition.blind_ante == 3:
            cleared_ante3_boss = True
        if stop_after_ante is not None and (
            transition.curr.ante > stop_after_ante
            or (transition.boss_beaten and transition.blind_ante == stop_after_ante)):
            break
    return cleared_ante3_boss
