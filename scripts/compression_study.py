r"""How does the pulse fade as video compression increases?  Needs ffmpeg and UBFC-rPPG videos (vid.avi + ground_truth.txt).
  winget install ffmpeg                       (then open a NEW PowerShell window)
  python scripts/compression_study.py --root data\ubfc_small
Re-encodes the first 30 s of each subject at several H.264 CRF settings and runs the same pulse pipeline on each version.
FaceForensics++ c23 and c40 are described as CRF 23 and CRF 40. Windows are 10 s, like the FaceForensics++ pulse analysis."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from engine.compression_study import by_subject, encode, ffmpeg_available, run_study, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/ubfc_small")
    ap.add_argument("--crf", type=int, nargs="+", default=[18, 23, 28, 33, 38, 40])
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--max-subjects", type=int, default=5)
    ap.add_argument("--work", default="cache/compression_study")
    ap.add_argument("--pix-fmt", default="yuv420p", help="yuv420p (usual) or yuv444p (full colour resolution)")
    ap.add_argument("--preset", default=None, help="x264 preset, e.g. slow (default: ffmpeg's default)")
    ap.add_argument("--keep", action="store_true", help="keep the re-encoded files")
    a = ap.parse_args()
    if not ffmpeg_available():
        raise SystemExit("ffmpeg was not found. Install it with:  winget install ffmpeg   then open a NEW PowerShell window and retry.")
    subjects = {}
    for sub in sorted(Path(a.root).glob("subject*"))[: a.max_subjects]:
        vid, gtp = sub / "vid.avi", sub / "ground_truth.txt"
        if not vid.exists():
            print(f"{sub.name}: skipped (no vid.avi: the video file is needed to re-encode it)")
            continue
        gt = np.loadtxt(gtp) if gtp.exists() else None
        subjects[sub.name] = (vid, gt[1] if gt is not None else None, gt[2] if gt is not None else None)
    if not subjects:
        raise SystemExit("no UBFC videos found under " + a.root + ". The study needs the original vid.avi files; if you deleted them, "
                         "download a few subjects again (DATASET_2).")
    from engine.preprocess.face import FaceROIExtractor
    enc = lambda src, dst, crf, secs: encode(src, dst, crf, secs, a.pix_fmt, a.preset)
    print(f"encoding with pixel format {a.pix_fmt}, preset {a.preset or 'default'}; CRF 0 = lossless")
    rows = run_study(subjects, a.crf, a.work, FaceROIExtractor(), a.seconds, encode_fn=enc, keep=a.keep)
    out = Path(a.work); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.pix_fmt}" + (f"_{a.preset}" if a.preset else "")
    rows.to_csv(out / f"results_{tag}.csv", index=False)
    T = summarize(rows)
    T.to_csv(out / f"summary_{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"\n== pulse vs compression (POS method, 10 s windows; {a.pix_fmt}) ==")
    show = T.copy()
    for c in ("pos_share_above_0db", "pos_share_above_3db"):
        show[c] = show[c].map("{:.0%}".format)
    print(show.round(2).to_string(index=False))
    print("\n== median POS SNR (dB) per subject ==")
    print(by_subject(rows).round(1).to_string())
    print("\nFor reference, real videos in FaceForensics++ c23 had a median POS SNR of -2.4 dB (10 s windows) and none above 3 dB.")
    print(f"Per-window results: {out / f'results_{tag}.csv'}")


if __name__ == "__main__":
    main()
