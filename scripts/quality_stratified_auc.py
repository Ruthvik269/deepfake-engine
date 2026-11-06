"""Does the frequency cue work better on better-quality video?
python scripts/quality_stratified_auc.py --features cache/ff/frame_features_c23.csv
Uses out-of-fold predictions over ALL videos (person-grouped 5-fold), then AUC per tercile of each quality measure.
With about 20 real videos per tercile the intervals are wide: look for large, consistent gaps only."""
import argparse

import pandas as pd
from sklearn.metrics import roc_auc_score

from engine.training.rppg_baseline import add_uid
from engine.training.stratified import oof_predictions, stratified_auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="cache/ff/frame_features_c23.csv")
    ap.add_argument("--metrics", nargs="+", default=["q_crop_px", "q_sharpness", "q_blockiness", "q_brightness"])
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    df = add_uid(pd.read_csv(a.features)).dropna().reset_index(drop=True)
    cols = [c for c in df.columns if c.startswith("freq_")]
    p = oof_predictions(df, cols)
    print(f"{len(df)} videos; frequency cue, out-of-fold AUC over all videos: {roc_auc_score(df.label, p):.3f}\n")
    out = pd.concat([stratified_auc(df, p, m, 3, a.boot) for m in a.metrics])
    print(out.round(3).to_string(index=False))
    print("\nbin 0 = lowest third of that measure, bin 2 = highest. If AUC rises or falls consistently across bins")
    print("for a measure, that measure predicts how far the cue can be trusted. Overlapping intervals mean no evidence yet.")


if __name__ == "__main__":
    main()
