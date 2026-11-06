"""How often does a face tracker find a face in the frames the crop extractor actually samples?

The extractor takes about 12 frames per video, roughly a second apart, in order. A tracker in video mode treats them as consecutive frames and
tries to follow the face from the previous one; an image-mode tracker detects each frame on its own. This module compares such trackers on the
same sampled frames, in the same order and with the same persistent state as in the real pipeline."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from engine.preprocess.crops import sample_indices


def read_sampled_frames(path: str, k: int = 12) -> list:
    """The BGR frames at the indices the crop extractor samples, read sequentially."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = set(sample_indices(n, k).tolist()) if n > 0 else set()
    frames, i = [], 0
    while want and i <= max(want):
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            frames.append(frame)
        i += 1
    cap.release()
    return frames


def diagnose(videos: pd.DataFrame, detectors: dict, k: int = 12, log=lambda *a: None):
    """videos: columns path, label. detectors: name -> landmarks(frame_bgr) -> points or None (kept alive across videos, like the pipeline).
    Returns (per-video counts, per-video hit patterns as strings of '#' found and '.' missed)."""
    rows, pats = [], []
    for r in videos.itertuples(index=False):
        try:
            frames = read_sampled_frames(r.path, k)
        except Exception as e:
            log(f"skipped {r.path}: {e}")
            continue
        rec, pat = {"path": r.path, "label": int(r.label), "sampled": len(frames)}, {"path": r.path}
        for name, fn in detectors.items():
            hits = [fn(f) is not None for f in frames]
            rec[f"{name}_found"] = int(sum(hits))
            pat[name] = "".join("#" if h else "." for h in hits)
        rows.append(rec)
        pats.append(pat)
    return pd.DataFrame(rows), pd.DataFrame(pats)


def summarize(per_video: pd.DataFrame, names, min_found: int = 4) -> pd.DataFrame:
    out = []
    total = max(int(per_video.sampled.sum()), 1)
    for name in names:
        found = per_video[f"{name}_found"]
        out.append({"tracker": name, "videos": len(per_video), "frames_found": float(found.sum() / total),
                    f"videos_with_{min_found}_plus": float((found >= min_found).mean()),
                    "videos_with_all": float((found == per_video.sampled).mean())})
    return pd.DataFrame(out)


def rescue_rate(patterns: pd.DataFrame, base: str, better: str) -> float:
    """Of the frames where `better` finds a face, the share where `base` misses it."""
    found = rescued = 0
    for a, b in zip(patterns[base], patterns[better]):
        found += b.count("#")
        rescued += sum(1 for x, y in zip(a, b) if x == "." and y == "#")
    return rescued / found if found else float("nan")
