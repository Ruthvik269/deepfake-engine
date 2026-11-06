"""Train/evaluate the rPPG-only baseline.  python scripts/train_rppg_baseline.py --features cache/ff/rppg_features_c23.csv"""
import argparse

import pandas as pd

from engine.training.rppg_baseline import add_uid, evaluate_baseline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="cache/ff/rppg_features_c23.csv")
    a = ap.parse_args()
    df = add_uid(pd.read_csv(a.features))
    print(df.groupby(["split", "label"]).uid.nunique().unstack(fill_value=0).rename(
        columns={0: "real videos", 1: "fake videos"}))
    res = evaluate_baseline(df)
    print(f"\nfeatures used: {res['n_features']}")
    for name, r in res["models"].items():
        print(f"\n== {name} ==")
        if "cv_auc_train_grouped" in r:
            print(f"person-grouped CV AUC on train: {r['cv_auc_train_grouped']:.3f}")
        for s in ("val", "test"):
            if s in r:
                x = r[s]
                print(f"{s}: video AUC {x['video_auc']:.3f} | window AUC {x['window_auc']:.3f} | "
                      f"video acc {x['video_acc']:.3f} | balanced acc {x['video_balanced_acc']:.3f} | n={x['n_videos']}")
        if "test_auc_by_method" in r:
            print("test AUC real vs each method:",
                  {k: round(v, 3) for k, v in r["test_auc_by_method"].items()})
    print("\nNote: chance level is AUC 0.5. Real videos are ~20% of the data, so use AUC / balanced acc, not plain accuracy.")


if __name__ == "__main__":
    main()
