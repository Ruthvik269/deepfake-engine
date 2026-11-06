"""How often do the two quality checks disagree on FaceForensics++ videos they were built from?
  python scripts/check_level_agreement.py
For every validation and test video at c23 and c40 (known true level) this compares the level classifier with the
nearest-level distance used by the familiarity check. If they disagree often on ordinary videos, the new 'checks disagree'
warning will be noisy and one of the two needs fixing."""
import argparse

import pandas as pd

from engine.bundle import Bundle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="models/bundle")
    ap.add_argument("--cache", default="cache/ff")
    a = ap.parse_args()
    b = Bundle.load(a.bundle)
    rows = []
    for lv in b.levels:
        df = pd.read_csv(f"{a.cache}/frame_features_{lv}.csv", dtype={"uid": str})
        df = df[df.split.isin(["val", "test"])]
        for q in df[b.d["quality_cols"]].to_dict("records"):
            rows.append({"true": lv, "classifier": b.detect_level(q)[0], "nearest": b.familiarity(q)["nearest_level"]})
    R = pd.DataFrame(rows)
    print(f"{len(R)} held-out videos")
    for lv in b.levels:
        d = R[R.true == lv]
        print(f"true {lv}: classifier right {(d.classifier == lv).mean():.0%}, nearest-distance right {(d.nearest == lv).mean():.0%}, "
              f"the two disagree {(d.classifier != d.nearest).mean():.0%}")
    print(f"overall disagreement: {(R.classifier != R.nearest).mean():.1%}")
    idx = {lv: i for i, lv in enumerate(b.levels)}
    R["fires"] = R.classifier.map(idx) < R.nearest.map(idx)             # classifier says lighter compression than the measurements
    print("the engine's warning fires only when the classifier says LIGHTER compression than the measurements suggest:")
    for lv in b.levels:
        print(f"  true {lv}: fires on {R[R.true == lv].fires.mean():.1%} of held-out videos")


if __name__ == "__main__":
    main()
