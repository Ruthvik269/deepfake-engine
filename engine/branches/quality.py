"""Video-quality measurements: the inputs of the future quality estimator.

blockiness is computed on a crop whose top-left corner sits on the codec's 16-pixel grid,
so 8x8 transform-block boundaries stay aligned."""
from __future__ import annotations

import os

import cv2
import numpy as np

QUALITY_NAMES = ["q_sharpness", "q_blockiness", "q_brightness", "q_contrast", "q_crop_px", "q_face_frac",
                 "q_bitrate_kbps", "q_height", "q_fps"]


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def blockiness(gray: np.ndarray, block: int = 8) -> float:
    """Mean gradient across 8x8 block boundaries / mean gradient elsewhere (about 1 = no blocking)."""
    g = gray.astype(np.float64)
    ratios = []
    for axis in (0, 1):
        d = np.abs(np.diff(g, axis=axis))
        idx = np.arange(d.shape[axis]) % block == block - 1
        d = np.moveaxis(d, axis, 0)
        edge, rest = d[idx].mean(), d[~idx].mean()
        ratios.append(edge / (rest + 1e-8))
    return float(np.mean(ratios))


def frame_quality(gray_native: np.ndarray, face_frac: float) -> dict:
    return {"q_sharpness": sharpness(gray_native), "q_blockiness": blockiness(gray_native),
            "q_brightness": float(gray_native.mean()), "q_contrast": float(gray_native.std()),
            "q_crop_px": float(min(gray_native.shape[:2])), "q_face_frac": float(face_frac)}


def video_quality(per_frame: list[dict], path: str, height: int, fps: float, n_frames: int) -> dict:
    """Average the per-frame measurements and add file-level ones (bitrate, height, fps)."""
    out = {k: float(np.mean([f[k] for f in per_frame])) for k in per_frame[0]} if per_frame else {}
    seconds = n_frames / fps if fps > 0 and n_frames > 0 else float("nan")
    out["q_bitrate_kbps"] = os.path.getsize(path) * 8 / 1000 / seconds if seconds == seconds and seconds > 0 else float("nan")
    out["q_height"], out["q_fps"] = float(height), float(fps)
    return out
