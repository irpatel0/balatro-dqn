from .runner import run_episode
from tqdm import tqdm

BLINDS = [(ante, blind) for ante in range(1, 4) for blind in ("Small", "Big", "Boss")]

def evaluate_final(agent, env, episodes):
    rows = []
    print("Starting Evaluation")
    for i in tqdm(range(episodes)):
        cleared = {key: False for key in BLINDS}

        #mark a blind as cleared
        def record(transition):
            if transition.blind_beaten:
                key = (transition.blind_ante, transition.prev.blind_on_deck)
                if key in cleared:
                    cleared[key] = True

        #run an episode and log results
        seed = f"EVAL_{i}"
        run_episode(agent, env, seed, on_transition=record, stop_after_ante=3)
        rows.append({
            (ante, blind): int(cleared[(ante, blind)])
            for ante, blind in BLINDS
        })

    #tally the final results
    for ante, blind in BLINDS:
        count = sum(row[(ante, blind)] for row in rows)
        print(f"Ante {ante} {blind}: {count}/{episodes} ({count / episodes:.2%})")
    return rows
