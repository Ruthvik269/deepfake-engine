"""Compare cue groups on frame-level features (one row per video), official splits.
python scripts/train_cue_baseline.py --features cache/ff/frame_features_c23.csv
The quality-only row is a CONTROL: if it separates real from fake, compression/format differences
between real and fake files could be leaking into the other results."""
import argparse

import pandas as pd

from engine.training.rppg_baseline import add_uid, evaluate_baseline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="cache/ff/frame_features_c23.csv")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    df = add_uid(pd.read_csv(a.features))
    cols = [c for c in df.columns if df[c].dtype.kind in "fi"]
    freq = [c for c in cols if c.startswith("freq_")]
    qual = [c for c in cols if c.startswith("q_")]
    print(df.groupby(["split", "label"]).uid.nunique().unstack(fill_value=0).rename(columns={0: "real", 1: "fake"}))
    file_level = [c for c in qual if c in ("q_bitrate_kbps", "q_height", "q_fps")]
    crop_q = [c for c in qual if c not in file_level]
    sets = {"frequency": freq, "face-crop quality only (control)": crop_q,
            "file-level only: bitrate, height, fps (strict control)": file_level, "frequency + quality": freq + qual}
    out, by_method = [], {}
    for name, subset in sets.items():
        df_ = df.dropna(subset=subset)
        res = evaluate_baseline(df_, subset)
        for model, r in res["models"].items():
            out.append({"cue": name, "model": model, "grouped CV (train)": r.get("cv_auc_train_grouped"),
                        "val AUC": r.get("val", {}).get("video_auc"), "test AUC": r.get("test", {}).get("video_auc")})
            if name == "frequency" and model == "logreg":
                by_method = r.get("test_auc_by_method", {})
    print("\n== video-level AUC (0.5 = chance) ==")
    print(pd.DataFrame(out).round(3).to_string(index=False))
    if by_method:
        print("\nfrequency / logreg, test AUC real vs each method:", {k: round(v, 3) for k, v in by_method.items()})
    print("\nRead CV and validation more than the small test split.")


if __name__ == "__main__":
    main()
