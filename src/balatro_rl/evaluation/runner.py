from jackdaw.env import Transition
from ..action_selection import generate_action


#Return whether the run cleared the Ante 3 boss
def run_episode(agent, env, seed, on_transition=None, stop_after_ante=3):
    obs, mask, info = env.reset(seed=seed)
    terminated = truncated = False
    cleared_ante3_boss = False
    while not (terminated or truncated):
        _, action = generate_action(agent, obs, mask, info, epsilon=0, encoded_state=None)
        obs, terminated, truncated, mask, info = env.step(action)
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
