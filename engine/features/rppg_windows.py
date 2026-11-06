"""Turn cached ROI colour traces of one video into per-window rPPG feature rows."""
from __future__ import annotations

import numpy as np

from engine.base import WindowData
from engine.branches.rppg import RPPGBranch
from engine.preprocess import make_windows
from engine.preprocess.face import ROI_LANDMARKS

DEFAULT_ROI_NAMES = list(ROI_LANDMARKS)


def video_window_features(traces: np.ndarray, valid: np.ndarray, fps: float,
                          win_s: float = 10.0, hop_s: float = 5.0, min_win_s: float = 4.0,
                          min_valid: float = 0.8, roi_names=None) -> list[dict]:
    """traces (T, R, 3), valid (T,). Windows with too little video or too few
    face-found frames are dropped."""
    roi_names = roi_names or DEFAULT_ROI_NAMES
    branch = RPPGBranch()
    rows = []
    for s, e in make_windows(len(traces), fps, win_s, hop_s):
        if (e - s) / fps < min_win_s:
            continue
        v = float(np.mean(valid[s:e]))
        if v < min_valid:
            continue
        w = WindowData(traces[s:e], fps, roi_names, valid_fraction=v, start_s=s / fps)
        out = branch.extract(w)
        d = out.as_dict()
        d["confidence"] = out.confidence
        d["start_s"] = s / fps
        rows.append(d)
    return rows
