"""Heart-rate accuracy of green / CHROM / POS on UBFC-rPPG (DATASET_2 layout):
  <root>/subjectN/vid.avi  and  <root>/subjectN/ground_truth.txt (rows: PPG, HR, time)
python scripts/eval_ubfc.py --root data/ubfc_small --win 20 --hop 10"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from engine.branches.rppg import signal as S
from engine.preprocess import make_windows
from engine.preprocess.face import FaceROIExtractor

MIN_FACE_FRACTION = 0.8


def load_gt(path: Path):
    gt = np.loadtxt(path)
    return gt[1], gt[2]          # HR (bpm), time (s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--win", type=float, default=20.0)
    ap.add_argument("--hop", type=float, default=10.0)
    ap.add_argument("--cache", default="cache/ubfc")
    a = ap.parse_args()

    cache = Path(a.cache); cache.mkdir(parents=True, exist_ok=True)
    ext = None
    rows = []
    for sub in sorted(Path(a.root).glob("subject*")):
        vid, gtp = sub / "vid.avi", sub / "ground_truth.txt"
        npz = cache / f"{sub.name}.npz"
        if not gtp.exists() or not (vid.exists() or npz.exists()):
            print(f"{sub.name}: skipped (needs ground_truth.txt, plus vid.avi unless its traces are cached)")
            continue
        if npz.exists():
            d = np.load(npz); traces, valid, fps = d["traces"], d["valid"], float(d["fps"])
        else:
            ext = ext or FaceROIExtractor()
            traces, valid, fps = ext.process_video(str(vid))
            np.savez(npz, traces=traces, valid=valid, fps=fps)
        face_frac = float(np.mean(valid)) if len(valid) else 0.0
        print(f"{sub.name}: frames={len(traces)} fps={fps:.2f} face-found={face_frac:.1%}")
        if face_frac < MIN_FACE_FRACTION:
            print(f"  -> skipped: face found in under {MIN_FACE_FRACTION:.0%} of frames")
            continue
        gt_hr, gt_t = load_gt(gtp)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # frames with no face are NaN
            rgb = np.nanmean(traces, axis=1)
        for s, e in make_windows(len(rgb), fps, a.win, a.hop):
            m = (gt_t >= s / fps) & (gt_t < e / fps)
            if not m.any():
                continue
            for method in S.METHODS:
                hr, snr = S.estimate_hr(S.extract_pulse(rgb[s:e], fps, method), fps)
                rows.append(dict(subject=sub.name, method=method, start_s=s / fps,
                                 pred_hr=hr, gt_hr=float(gt_hr[m].mean()), snr=snr))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no usable subjects found - check --root and the messages above")
    df["err"] = (df["pred_hr"] - df["gt_hr"]).abs()
    summary = []
    for method, g in df.groupby("method"):
        r = np.corrcoef(g["pred_hr"], g["gt_hr"])[0, 1] if len(g) > 2 else float("nan")
        summary.append(dict(method=method, windows=len(g), MAE_bpm=g["err"].mean(),
                            RMSE_bpm=float(np.sqrt((g["err"] ** 2).mean())), pearson_r=r))
    print()
    print(pd.DataFrame(summary).set_index("method").round(2))
    df.to_csv(cache / "ubfc_results.csv", index=False)
    print(f"\nper-window results saved to {cache / 'ubfc_results.csv'}")


if __name__ == "__main__":
    main()
