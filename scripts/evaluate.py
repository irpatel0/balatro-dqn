from pathlib import Path
import sys

project_src = str(Path(__file__).resolve().parents[1] / "src")
if project_src not in sys.path:
    sys.path.insert(0, project_src)

from balatro_rl.evaluation.final import main

if __name__ == "__main__":
    main()
