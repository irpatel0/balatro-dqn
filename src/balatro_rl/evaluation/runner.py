"""Shared phase handling and episode execution for evaluation workflows."""

from jackdaw.env import FactoredAction, Transition

from ..agents.shop import shop_heuristic


def generate_action(agent, obs, use_shop=True, epsilon=0.0, return_action_id=False):
    phase = obs.global_context[:6]
    phase_idx = int(phase.argmax()) if (phase == 1).any() else -1
    if phase_idx == 0:
        action = FactoredAction(action_type=2)
    elif phase_idx == 1:
        action_id, action = agent.make_action(obs, epsilon=epsilon)
        return (action_id, action) if return_action_id else action
    elif phase_idx == 2:
        action = FactoredAction(action_type=4)
    elif phase_idx == 3:
        action = shop_heuristic(obs) if use_shop else FactoredAction(action_type=6)
    else:
        action = FactoredAction(action_type=6)
    return (None, action) if return_action_id else action


def run_episode(agent, env, seed, use_shop=True, on_transition=None, stop_after_ante=None):
    obs, _, info = env.reset(seed=seed)
    terminated = truncated = False
    while not (terminated or truncated):
        action = generate_action(agent, obs, use_shop=use_shop)
        next_obs, terminated, truncated, _, info = env.step(action)
        transition = Transition.from_step(action, terminated, truncated, info)
        if on_transition is not None:
            on_transition(transition)
        obs = next_obs
        state = info.get("state")
        if stop_after_ante is not None and state is not None and state.ante > stop_after_ante:
            break
    return info
