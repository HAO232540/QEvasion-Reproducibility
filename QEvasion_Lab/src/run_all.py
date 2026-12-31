"""One-command experiment pipeline (CPU). Run from the project root or anywhere.

Example:
  python src/run_all.py
The original datasets and MiniLM checkpoint must already be in the parent data/model dirs.
"""
from pathlib import Path
import subprocess
import sys
import time

SRC = Path(__file__).resolve().parent
STAGES = [
    "eda.py", "train_classical.py", "train_pretrained_features.py", "improve_model.py",
    "run_transfer.py", "analyze_results.py", "make_figures.py",
]


def main():
    for name in STAGES:
        t0 = time.time()
        print(f"\n===== START {name} =====", flush=True)
        subprocess.run([sys.executable, "-u", str(SRC / name)], check=True)
        print(f"===== DONE {name} ({time.time()-t0:.1f}s) =====", flush=True)
    print("\nAll experiment stages completed successfully.", flush=True)


if __name__ == "__main__":
    main()
