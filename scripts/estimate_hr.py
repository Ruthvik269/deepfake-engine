"""Estimate heart rate from a face video.  python scripts/estimate_hr.py clip.mp4 --method pos"""
import argparse

import numpy as np

from engine.branches.rppg import signal as S
from engine.preprocess.face import FaceROIExtractor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--method", default="pos", choices=list(S.METHODS))
    ap.add_argument("--max-seconds", type=float, default=30.0)
    a = ap.parse_args()

    ext = FaceROIExtractor()
    traces, valid, fps = ext.process_video(a.video, a.max_seconds)
    print(f"frames={len(traces)} fps={fps:.2f} face-found={valid.mean():.1%}")
    rgb = np.nanmean(traces, axis=1)
    hr, snr = S.estimate_hr(S.extract_pulse(rgb, fps, a.method), fps)
    print(f"[{a.method}] all ROIs: {hr:.1f} bpm (SNR {snr:.1f} dB)")
    for i, name in enumerate(ext.roi_names):
        h, s = S.estimate_hr(S.extract_pulse(traces[:, i], fps, a.method), fps)
        print(f"  {name:12s} {h:6.1f} bpm (SNR {s:5.1f} dB)")


if __name__ == "__main__":
    main()
