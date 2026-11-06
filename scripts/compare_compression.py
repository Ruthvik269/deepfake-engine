"""Same real videos, two compression levels: does less compression give a stronger pulse?
Extract features for each first, e.g.
  python scripts/extract_features.py --compression raw      (after downloading raw videos)
then:
  python scripts/compare_compression.py --a cache/ff/rppg_features_raw.csv --b cache/ff/rppg_features_c23.csv"""
import argparse

import pandas as pd

from engine.training.feature_analysis import paired_snr_comparison


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="cache/ff/rppg_features_raw.csv", help="less compressed")
    ap.add_argument("--b", default="cache/ff/rppg_features_c23.csv", help="more compressed")
    ap.add_argument("--col", default="snr_pos")
    x = ap.parse_args()
    r = paired_snr_comparison(pd.read_csv(x.a), pd.read_csv(x.b), x.col)
    print(f"Real videos present in both files: {r['videos']}   (feature: {x.col}, per-video mean)")
    print(f"median SNR  A (less compressed): {r['median_a']:.2f} dB   B (more compressed): {r['median_b']:.2f} dB")
    print(f"median paired difference A - B:  {r['median_diff_a_minus_b']:.2f} dB;  A higher for {r['share_a_higher']:.0%} of videos")
    print(f"videos above 0 dB:  A {r['share_a_above_0dB']:.0%}   B {r['share_b_above_0dB']:.0%}")
    print(f"videos above 3 dB:  A {r['share_a_above_3dB']:.0%}   B {r['share_b_above_3dB']:.0%}")
    print("\nWith few videos this is only indicative. UBFC reference: median about 4 dB at 20 s windows.")


if __name__ == "__main__":
    main()
