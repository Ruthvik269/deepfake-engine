"""Which feature group carries the baseline's signal?  Also compares pulse quality on
clean UBFC video vs FaceForensics++.
python scripts/ablate_rppg_features.py"""
import argparse
from pathlib import Path

import pandas as pd

from engine.training.rppg_baseline import add_uid, evaluate_baseline, feature_columns

PULSE_PREFIXES = ("hr_", "snr_", "coh_", "corr_", "roi_hr_std", "method_hr_std")


def feature_sets(cols):
    return {
        "all features": cols,
        "wideband_ratio only": ["wideband_ratio"],
        "all except wideband_ratio": [c for c in cols if c != "wideband_ratio"],
        "pulse features only (no wideband)": [c for c in cols if c.startswith(PULSE_PREFIXES)],
    }


def snr_table(df, snr_cols):
    rows = []
    for name, col in snr_cols.items():
        x = df[col]
        rows.append(dict(method=name, windows=len(x), median_snr_db=x.median(),
                         share_above_0dB=(x > 0).mean(), share_above_3dB=(x > 3).mean()))
    return pd.DataFrame(rows).set_index("method").round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="cache/ff/rppg_features_c23.csv")
    ap.add_argument("--ubfc", default="cache/ubfc/ubfc_results.csv")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    df = add_uid(pd.read_csv(a.features))
    cols = feature_columns(df)

    print("== Pulse strength: clean UBFC video vs FaceForensics++ (real videos only) ==")
    ff_real = df[df.label == 0]
    print("FaceForensics++ c23, real, 10 s windows:")
    print(snr_table(ff_real, {"green": "snr_green", "chrom": "snr_chrom", "pos": "snr_pos"}))
    if Path(a.ubfc).exists():
        u = pd.read_csv(a.ubfc)
        print("\nUBFC-rPPG, 20 s windows (different window length, so only roughly comparable):")
        rows = {m: g for m, g in u.groupby("method")}
        print(pd.DataFrame([dict(method=m, windows=len(g), median_snr_db=g.snr.median(),
                                 share_above_0dB=(g.snr > 0).mean(), share_above_3dB=(g.snr > 3).mean())
                            for m, g in rows.items()]).set_index("method").round(3))
    else:
        print(f"\n(no {a.ubfc} found; run scripts/eval_ubfc.py to create it)")

    print("\n== Feature-group ablation (video-level AUC; 0.5 = chance) ==")
    out = []
    for set_name, subset in feature_sets(cols).items():
        res = evaluate_baseline(df, subset)
        for model, r in res["models"].items():
            out.append({"feature set": set_name, "model": model,
                        "grouped CV (train)": r.get("cv_auc_train_grouped"),
                        "val AUC": r.get("val", {}).get("video_auc"),
                        "test AUC": r.get("test", {}).get("video_auc")})
    print(pd.DataFrame(out).round(3).to_string(index=False))
    print("\nRead the CV and val columns more than the small test split.")


if __name__ == "__main__":
    main()
