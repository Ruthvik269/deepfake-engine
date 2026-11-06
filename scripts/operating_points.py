r"""How many fakes does the engine catch at a given false-alarm rate? (the whole trade-off, not one threshold)
  python scripts/operating_points.py
  python scripts/operating_points.py --ext dfd=cache/external/dfd.csv --ext other=cache/external/other.csv
Uses the CNN's own score, so it shows ranking quality independent of any threshold. Intervals: 95%, resampling people.
The FaceForensics++ validation videos were used to pick the training epoch, so the val+test rows are slightly optimistic."""
import argparse
from pathlib import Path

import pandas as pd

from engine.operating import load_external_set, load_ff_set, operating_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/ff")
    ap.add_argument("--ext", action="append", default=[], help="name=path of an evaluate_external.py result file (repeatable)")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 40)
    sets = {}
    for lv in ("c23", "c40"):
        f = Path(a.cache) / f"finetune_preds_{lv}.csv"
        if f.exists():
            sets[f"FaceForensics++ {lv} (test)"] = load_ff_set(f, lv, ["test"])
            sets[f"FaceForensics++ {lv} (val+test)"] = load_ff_set(f, lv, ["val", "test"])
    for spec in a.ext or ["dfd=cache/external/dfd.csv"]:
        name, path = spec.split("=", 1)
        if Path(path).exists():
            sets[name] = load_external_set(path)
        else:
            print(f"(skipped {name}: {path} not found)")
    T = operating_table(sets, n_boot=a.boot)
    for name in sorted(set(sets) - set(T.set)):
        print(f"(skipped {name}: it needs both real and fake videos)")
    print(T.round(3).to_string(index=False))
    print("\nRead across a row: asking for fewer false alarms means catching fewer fakes. Wide intervals mean few real videos or few people.")


if __name__ == "__main__":
    main()
