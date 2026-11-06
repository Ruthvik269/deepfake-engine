"""How strong is the pulse in a video, or in every video in a folder (searched recursively)?
python scripts/pulse_quality_folder.py data\\clip.mp4
python scripts/pulse_quality_folder.py data\\DFD
Reference: UBFC-rPPG gives a median SNR of about 4 dB (POS/CHROM); FaceForensics++ c23 about -2.4 dB."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from engine.features.rppg_windows import video_window_features
from engine.training.feature_analysis import pulse_quality_summary

EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="a video file or a folder of videos")
    ap.add_argument("--win", type=float, default=10.0)
    ap.add_argument("--hop", type=float, default=5.0)
    ap.add_argument("--max-seconds", type=float, default=40.0)
    ap.add_argument("--limit", type=int, default=0, help="0 = all videos found")
    a = ap.parse_args()

    p = Path(a.path)
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.suffix.lower() in EXT)
    if a.limit:
        files = files[: a.limit]
    if not files:
        raise SystemExit(f"no videos found under {p}")
    from engine.preprocess.face import FaceROIExtractor
    ext = FaceROIExtractor()
    rows, per_video = [], []
    for i, f in enumerate(files, 1):
        try:
            traces, valid, fps = ext.process_video(str(f), a.max_seconds)
            feats = video_window_features(traces, valid, fps, a.win, a.hop)
        except Exception as e:
            print(f"[{i}/{len(files)}] {f.name}: failed ({str(e)[:60]})")
            continue
        rows += feats
        snr = np.median([x["snr_pos"] for x in feats]) if feats else float("nan")
        per_video.append(snr)
        print(f"[{i}/{len(files)}] {f.name}: {len(traces) / fps:.0f} s, {fps:.0f} fps, face found "
              f"{np.mean(valid):.0%}, windows {len(feats)}, median POS SNR {snr:.1f} dB")
    if not rows:
        raise SystemExit("no usable windows (face not found, or videos shorter than the window)")
    df = pd.DataFrame(rows)
    print(f"\nSummary over {len(per_video)} videos, {len(df)} windows ({a.win:.0f} s windows):")
    print(pulse_quality_summary(df))
    print("\nReference: UBFC about 4 dB, FaceForensics++ c23 about -2.4 dB.")


if __name__ == "__main__":
    main()
