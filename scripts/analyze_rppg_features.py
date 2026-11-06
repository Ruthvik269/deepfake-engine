"""Which rPPG features separate real from fake, and is the pulse detectable?
python scripts/analyze_rppg_features.py --features cache/ff/rppg_features_c23.csv"""
import argparse

import pandas as pd

from engine.training.feature_analysis import feature_report, pulse_quality


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="cache/ff/rppg_features_c23.csv")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    df = pd.read_csv(a.features)
    pd.set_option("display.width", 200)

    print("== Pulse detectability (window level, POS method) ==")
    print(pulse_quality(df).round(3))
    print("\n== Per-feature AUC, video level: P(fake value > real value) ==")
    print("0.5 = no separation; below 0.5 means fakes have LOWER values. CI = 95% group bootstrap.")
    rep = feature_report(df, a.boot)
    print(rep.round(3).to_string(index=False))
    print("\nDescriptive only: do not tune features on this and then quote test scores.")


if __name__ == "__main__":
    main()
