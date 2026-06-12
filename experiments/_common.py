"""Shared CLI + path setup for experiment scripts."""
import argparse
import sys
from pathlib import Path

# Allow running without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def parse_args(default_seeds=(0, 1, 2)):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(default_seeds),
                    help="random seeds to sweep (one results JSON per seed)")
    ap.add_argument("--quick", action="store_true", help="reduced folds/members for smoke tests")
    return ap.parse_args()
