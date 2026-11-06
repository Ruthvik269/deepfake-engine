"""Does choosing the model by video quality beat a single model on a mixed-quality test set?
Needs the prediction files written by scripts/finetune_spatial.py, e.g.
  python scripts/routing_analysis.py --preds cache/ff/finetune_preds_c23.csv cache/ff/finetune_preds_c40.csv cache/ff/finetune_preds_c23+c40.csv
The pooled set is the validation + test videos at both levels. Epoch selection used validation data, so all numbers are
slightly optimistic; compare strategies with each other, not with outside results."""
import argparse
from pathlib import Path

import pandas as pd

from engine.training.routing import routing_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", default=["cache/ff/finetune_preds_c23.csv", "cache/ff/finetune_preds_c40.csv",
                                                   "cache/ff/finetune_preds_c23+c40.csv"])
    ap.add_argument("--levels", nargs="+", default=["c23", "c40"])
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    files = [f for f in a.preds if Path(f).exists()]
    for f in set(a.preds) - set(files):
        print(f"(missing, skipped: {f})")
    if len(files) < 2:
        raise SystemExit("need at least two prediction files from scripts/finetune_spatial.py")
    P = pd.concat([pd.read_csv(f, dtype={"uid": str}) for f in files])
    print("models found:", sorted(P.trained_on.unique()))
    print(routing_table(P, tuple(a.levels), a.boot).round(3).to_string(index=False))
    print("\npooled_auc: all videos at all levels in one ranking (one threshold). auc_at_X: only the videos at level X.")
    print("Intervals are 95% person-group bootstrap; non-overlapping intervals are the bar for calling a difference real.")


if __name__ == "__main__":
    main()
