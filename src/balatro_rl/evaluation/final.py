import csv
from pathlib import Path

from .runner import run_episode

NUM_ANTES = 3

BLINDS = [(ante, blind) for ante in range(1, NUM_ANTES+1) for blind in ("Small", "Big", "Boss")]


def evaluate_final(agent, env, episodes=10_000, start_index=0, output=None):
    rows = []
    for offset in range(episodes):
        cleared = {key: False for key in BLINDS}

        def record(transition):
            if transition.blind_beaten:
                key = (transition.blind_ante, transition.prev.blind_on_deck)
                if key in cleared:
                    cleared[key] = True

        seed = f"EVAL_{start_index + offset}"
        run_episode(agent, env, seed, on_transition=record, stop_after_ante=NUM_ANTES)
        rows.append({
            "seed": seed,
            **{f"ante{ante}_{blind.lower()}_cleared": int(cleared[(ante, blind)])
               for ante, blind in BLINDS},
        })

    for ante, blind in BLINDS:
        column = f"ante{ante}_{blind.lower()}_cleared"
        count = sum(row[column] for row in rows)
        print(f"Ante {ante} {blind}: {count}/{episodes} ({count / episodes:.2%})")
    if output:
        output_path = Path(output)
        if not output_path.is_absolute():
            output_path = Path(__file__).resolve().parents[3] / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Per-seed results written to {output_path}")
    return rows
