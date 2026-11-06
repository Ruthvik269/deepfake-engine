"""Controlled compression study: re-encode clean (uncompressed) video at several H.264 quality settings (CRF) and measure how the
pulse signal fades. FaceForensics++ c23 and c40 are described as H.264 at CRF 23 and 40; other encoder settings (preset, profile)
are not known to this code, so the match is approximate."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from engine.branches.rppg import signal as S
from engine.preprocess import make_windows

METHODS = ("green", "chrom", "pos")


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def encode(src: str, dst: str, crf: int, seconds: float = 30.0, pix_fmt: str = "yuv420p", preset: str | None = None) -> None:
    """H.264 re-encode at the same resolution and frame rate (no audio). Defaults: 4:2:0 colour and ffmpeg's default preset.
    crf 0 is lossless; pix_fmt yuv444p keeps full colour resolution (used to find out where the pulse is lost)."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-t", str(seconds), "-an", "-c:v", "libx264", "-crf", str(crf)]
    if preset:
        cmd += ["-preset", preset]
    cmd += ["-pix_fmt", pix_fmt, str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not Path(dst).exists():
        raise RuntimeError(f"ffmpeg failed: {r.stderr.strip()[:200]}")


def file_bitrate_kbps(path: str, seconds: float) -> float:
    return os.path.getsize(path) * 8 / 1000 / max(seconds, 1e-9)


def pulse_windows(traces: np.ndarray, fps: float, gt_hr=None, gt_t=None, win_s: float = 10.0, hop_s: float = 5.0) -> list[dict]:
    """Per-window pulse SNR and heart rate for each extraction method; error against ground truth when it is given."""
    rgb = np.nanmean(traces, axis=1)
    rows = []
    for s, e in make_windows(len(rgb), fps, win_s, hop_s):
        if (e - s) / fps < 0.8 * win_s:
            continue
        gt = None
        if gt_hr is not None:
            m = (gt_t >= s / fps) & (gt_t < e / fps)
            gt = float(np.mean(gt_hr[m])) if m.any() else None
        for method in METHODS:
            hr, snr = S.estimate_hr(S.extract_pulse(rgb[s:e], fps, method), fps)
            rows.append({"method": method, "start_s": s / fps, "snr_db": snr, "hr_bpm": hr, "gt_hr": gt,
                         "abs_err": abs(hr - gt) if gt is not None else None})
    return rows


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """rows: crf, subject, method, snr_db, abs_err, bitrate_kbps. One line per quality setting ('original' = the unencoded file)."""
    out = []
    order = {"original": -1}
    for crf, g in rows.groupby("crf"):
        pos, chrom = g[g.method == "pos"], g[g.method == "chrom"]
        out.append({"crf": crf, "bitrate_kbps": float(g.drop_duplicates(["subject"]).bitrate_kbps.mean()), "subjects": int(g.subject.nunique()),
                    "windows": int(len(pos)), "pos_median_snr_db": float(pos.snr_db.median()),
                    "pos_share_above_0db": float((pos.snr_db > 0).mean()), "pos_share_above_3db": float((pos.snr_db > 3).mean()),
                    "chrom_median_snr_db": float(chrom.snr_db.median()),
                    "pos_hr_mae_bpm": float(pos.abs_err.dropna().mean()) if pos.abs_err.notna().any() else float("nan")})
    T = pd.DataFrame(out)
    T["_k"] = T.crf.map(lambda c: order.get(c, int(c)) if str(c) != "original" else -1)
    return T.sort_values("_k").drop(columns="_k").reset_index(drop=True)


def by_subject(rows: pd.DataFrame) -> pd.DataFrame:
    """Median POS SNR per subject and quality setting, to show whether the trend is consistent across people."""
    pos = rows[rows.method == "pos"]
    return pos.pivot_table(index="subject", columns="crf", values="snr_db", aggfunc="median")


def run_study(subjects: dict, crfs, workdir: str, extractor, seconds: float = 30.0, encode_fn=encode, win_s: float = 10.0,
              hop_s: float = 5.0, keep: bool = False, log=print) -> pd.DataFrame:
    """subjects: name -> (video path, gt_hr array or None, gt_t array or None). extractor.process_video(path, max_seconds) -> traces, valid, fps."""
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (vid, gt_hr, gt_t) in subjects.items():
        for crf in ["original"] + list(crfs):
            if crf == "original":
                path, br = str(vid), None
            else:
                path = str(work / f"{name}_crf{crf}.mp4")
                encode_fn(str(vid), path, int(crf), seconds)
                br = file_bitrate_kbps(path, seconds)
            traces, valid, fps = extractor.process_video(path, seconds)
            if crf != "original" and len(traces) == 0:
                raise RuntimeError(f"OpenCV could not decode {path}; the colour format may be unsupported (try the default yuv420p)")
            if br is None:                                   # bitrate of the original file for the first `seconds`
                br = os.path.getsize(vid) * 8 / 1000 / (len(traces) / fps) if len(traces) else float("nan")
            log(f"{name} crf={crf}: {len(traces)} frames, face found {np.mean(valid):.0%}")
            for r in pulse_windows(traces, fps, gt_hr, gt_t, win_s, hop_s):
                rows.append({"subject": name, "crf": crf, "bitrate_kbps": br, **r})
            if crf != "original" and not keep:
                Path(path).unlink(missing_ok=True)
    return pd.DataFrame(rows)
