"""Frequency cue and quality features at two compression levels, same videos.
First extract features for each level:
  python scripts/extract_frame_features.py --compression c40
then:
  python scripts/compare_cues_across_compression.py --a cache/ff/frame_features_c23.csv --b cache/ff/frame_features_c40.csv"""
import argparse

import pandas as pd

from engine.training.compression import common_videos, cross_level_table, level_detection_auc
from engine.training.rppg_baseline import add_uid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="cache/ff/frame_features_c23.csv")
    ap.add_argument("--b", default="cache/ff/frame_features_c40.csv")
    ap.add_argument("--boot", type=int, default=200)
    x = ap.parse_args()
    pd.set_option("display.width", 200)
    da, db = add_uid(pd.read_csv(x.a)), add_uid(pd.read_csv(x.b))
    na, nb = da.compression.iloc[0], db.compression.iloc[0]
    levels = {na: da, nb: db}
    freq = [c for c in da.columns if c.startswith("freq_")]
    qual = [c for c in da.columns if c.startswith("q_")]
    both = common_videos(levels, freq + qual)
    print(f"videos present at both levels: {len(next(iter(both.values())))}")
    print("\n== frequency cue: train on the train split of one level, test on val+test of each level (same videos) ==")
    print(cross_level_table(levels, freq, x.boot).round(3).to_string(index=False))
    print(f"\n== can quality features tell {na} from {nb}?  grouped-CV AUC: {level_detection_auc(levels, qual):.3f}")
    print("\nIf the cue loses accuracy at the heavier level AND quality features reliably detect the level, a quality-aware")
    print("fusion can down-weight the cue exactly when it is unreliable. Intervals are 95% group bootstrap.")


if __name__ == "__main__":
    main()
