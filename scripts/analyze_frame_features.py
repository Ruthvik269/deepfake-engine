"""Which frame-level features separate real from fake? (video level, group-bootstrap 95% CI)
python scripts/analyze_frame_features.py --features cache/ff/frame_features_c23.csv
Descriptive only: do not pick features here and then quote test scores on the same data."""
import argparse

import pandas as pd

from engine.training.feature_analysis import feature_report
from engine.training.rppg_baseline import add_uid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="cache/ff/frame_features_c23.csv")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    rep = feature_report(add_uid(pd.read_csv(a.features)), a.boot).round(3)
    print("AUC = P(fake value > real value); 0.5 = no separation; below 0.5 means fakes have LOWER values.\n")
    print("== 12 strongest features ==")
    print(rep.head(12).to_string(index=False))
    print("\n== quality measurements (file-level ones are bitrate, height, fps) ==")
    print(rep[rep.feature.str.startswith("q_")].to_string(index=False))
    print("\nIf file-level features (bitrate, height, fps) separate real from fake, treat that as leakage of how the files were made.")


if __name__ == "__main__":
    main()
