"""Single-command end-to-end reproduction script for Tschisgale et al. (PRPER 2025)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from physics_olympiad_eval.cli import run_pipeline


if __name__ == "__main__":
    run_pipeline()
    print("Reproduction complete. Outputs written to results/ and data/processed/.")
