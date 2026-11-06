"""Spatial cue (frozen CNN embeddings): official splits, then optionally compression robustness.
python scripts/train_spatial_baseline.py --features cache/ff/spatial_resnet18_c23.csv
python scripts/train_spatial_baseline.py --features cache/ff/spatial_resnet18_c23.csv --other cache/ff/spatial_resnet18_c40.csv"""
import argparse

import pandas as pd

from engine.training.rppg_baseline import add_uid, evaluate_baseline, make_models_highdim
from engine.training.spatial_eval import cross_level_crop_table, sp_columns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="cache/ff/spatial_resnet18_c23.csv")
    ap.add_argument("--other", default=None, help="same backbone at another compression level")
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    df = add_uid(pd.read_csv(a.features, dtype={"video_id": str}, low_memory=False))
    cols = sp_columns(df)
    print(f"{df.uid.nunique()} videos, {len(df)} crops, {len(cols)} embedding dimensions")
    print(df.groupby(["split", "label"]).uid.nunique().unstack(fill_value=0).rename(columns={0: "real", 1: "fake"}))
    res = evaluate_baseline(df, cols, model_factory=make_models_highdim)
    print("\n== spatial cue, video-level AUC (crops averaged; 0.5 = chance) ==")
    for name, r in res["models"].items():
        print(f"{name}: grouped CV {r['cv_auc_train_grouped']:.3f} | val {r['val']['video_auc']:.3f} | test {r['test']['video_auc']:.3f}"
              f"  (crop-level val {r['val']['window_auc']:.3f})")
        print("   test AUC real vs each method:", {k: round(v, 3) for k, v in r["test_auc_by_method"].items()})
    if a.other:
        other = add_uid(pd.read_csv(a.other, dtype={"video_id": str}, low_memory=False))
        names = [df.compression.iloc[0], other.compression.iloc[0]]
        print(f"\n== compression robustness, same videos: {names[0]} vs {names[1]} (val+test, C=0.01) ==")
        print(cross_level_crop_table({names[0]: df, names[1]: other}, 0.01, a.boot).round(3).to_string(index=False))
    print("\nRead CV and validation more than the small test split.")


if __name__ == "__main__":
    main()
