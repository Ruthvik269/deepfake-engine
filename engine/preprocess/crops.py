"""Sample frames from a video and cut face crops (shared by the frequency, spatial and quality cues)."""
from __future__ import annotations

import os

import cv2
import numpy as np

from engine.branches.quality import frame_quality
from engine.preprocess.face import get_fps


def sample_indices(n_frames: int, k: int) -> np.ndarray:
    return np.unique(np.linspace(0, max(n_frames - 1, 0), k).round().astype(int))


def face_box(points: np.ndarray, W: int, H: int, margin: float = 0.25, grid: int = 16):
    """Square box around the landmarks plus margin; corner snapped to the codec grid."""
    x0, y0 = points.min(axis=0); x1, y1 = points.max(axis=0)
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bx0 = int(max(0, (cx - side / 2) // grid * grid)); by0 = int(max(0, (cy - side / 2) // grid * grid))
    bx1 = int(min(W, cx + side / 2)); by1 = int(min(H, cy + side / 2))
    return bx0, by0, bx1, by1


def extract_face_crops(path: str, k: int = 12, size: int = 224, margin: float = 0.25, landmark_fn=None):
    """Return (crops (n, size, size, 3) uint8 RGB, per-frame quality dicts, info dict).
    landmark_fn(frame_bgr) -> (N, 2) pixel points or None; default is the MediaPipe face landmarker."""
    if landmark_fn is None:
        from engine.preprocess.face import FaceROIExtractor
        ext = FaceROIExtractor(image_mode=True)      # sampled frames are far apart in time, so no frame-to-frame tracking
        landmark_fn = ext.landmarks
    if not os.path.isfile(path):
        raise FileNotFoundError(f"video file not found: {path} (current folder: {os.getcwd()})")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"the file exists but OpenCV cannot decode it as a video: {path}")
    fps, n = get_fps(cap), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = set(sample_indices(n, k).tolist()) if n > 0 else set()
    crops, quals, i, H = [], [], 0, 0
    while want and i <= max(want):
        ok, frame = cap.read()
        if not ok:
            break
        H, W = frame.shape[:2]
        if i in want:
            pts = landmark_fn(frame)
            if pts is not None:
                x0, y0, x1, y1 = face_box(np.asarray(pts, float), W, H, margin)
                if x1 - x0 >= 16 and y1 - y0 >= 16:
                    native = frame[y0:y1, x0:x1]
                    gray = cv2.cvtColor(native, cv2.COLOR_BGR2GRAY)
                    quals.append(frame_quality(gray, (x1 - x0) * (y1 - y0) / float(W * H)))
                    crops.append(cv2.cvtColor(cv2.resize(native, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    info = {"n_frames": n, "fps": fps, "height": H, "sampled": len(want), "found": len(crops)}
    return (np.array(crops, dtype=np.uint8) if crops else np.zeros((0, size, size, 3), np.uint8)), quals, info
