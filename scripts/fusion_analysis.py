"""Does fusing the CNN with the frequency cue help, and do quality-aware weights beat shared weights?
Needs the prediction files from scripts/finetune_spatial.py (the mixed c23+c40 run, or runs at each level) and the
frame features at both levels from scripts/extract_frame_features.py.
  python scripts/fusion_analysis.py
  python scripts/fusion_analysis.py --cnn-source matched
Evaluation set: validation + test videos at both levels, person-grouped cross-validation for the fusion weights.
The CNN's epoch was chosen on validation data, so all rows are slightly optimistic; compare rows with each other."""
import argparse

import pandas as pd

from engine.training.fusion import build_fusion_table, fusion_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", default=["cache/ff/finetune_preds_c23+c40.csv", "cache/ff/finetune_preds_c23.csv",
                                                   "cache/ff/finetune_preds_c40.csv"])
    ap.add_argument("--freq", nargs=2, default=["cache/ff/frame_features_c23.csv", "cache/ff/frame_features_c40.csv"])
    ap.add_argument("--levels", nargs=2, default=["c23", "c40"])
    ap.add_argument("--cnn-source", choices=["mixed", "matched"], default="mixed")
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    from pathlib import Path
    files = [f for f in a.preds if Path(f).exists()]
    P = pd.concat([pd.read_csv(f, dtype={"uid": str}) for f in files])
    freq = {lv: pd.read_csv(f, dtype={"uid": str, "video_id": str}) for lv, f in zip(a.levels, a.freq)}
    cols = [c for c in freq[a.levels[0]].columns if c.startswith("freq_")]
    T = build_fusion_table(P, freq, cols, a.cnn_source)
    print(f"CNN source: {a.cnn_source}; {T.uid.nunique()} videos x {len(a.levels)} levels = {len(T)} rows "
          f"({int((T.label == 0).sum())} real, {int((T.label == 1).sum())} fake rows)\n")
    print(fusion_table(T, tuple(a.levels), a.boot).round(3).to_string(index=False))
    print("\nA fused row only counts as better if its interval clearly clears the CNN-only row at the same level.")
    print("The quality-aware stacker is told each video's level (quality features detect it perfectly, AUC 1.0).")


if __name__ == "__main__":
    main()
