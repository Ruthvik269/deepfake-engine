"""Second chance for small or off-centre faces: a fast detector proposes a region, the landmark model is run on a
zoomed copy of it, and the landmarks are mapped back. Frames where nothing is found still count as 'no face'."""
from __future__ import annotations

import os

import cv2
import numpy as np


CASCADE_NAME = "haarcascade_frontalface_default.xml"


def cascade_candidates(explicit=None) -> list[str]:
    """Places where the cascade file may be, in order: explicit path, FACE_CASCADE variable, models/, OpenCV's data folder."""
    c = [str(explicit)] if explicit else []
    if os.environ.get("FACE_CASCADE"):
        c.append(os.environ["FACE_CASCADE"])
    c.append(os.path.join("models", CASCADE_NAME))
    data = getattr(cv2, "data", None)
    if data is not None:
        c.append(os.path.join(data.haarcascades, CASCADE_NAME))
    c.append(os.path.join(os.path.dirname(cv2.__file__), "data", CASCADE_NAME))
    return c


def _load_cascade(cascade_path=None):
    tried, casc = [], None
    for path in cascade_candidates(cascade_path):
        if not os.path.isfile(path):
            tried.append(f"{path} (not found)")
            continue
        c = cv2.CascadeClassifier(path)
        if c.empty():
            tried.append(f"{path} (found, but OpenCV could not load it)")
            continue
        casc = c
        break
    if casc is None:
        raise RuntimeError("OpenCV's frontal-face cascade file could not be loaded. Tried: " + "; ".join(tried))
    return casc


def haar_detector_all(min_size: int = 24, cascade_path=None):
    """OpenCV's frontal-face cascade. Returns detect(frame_bgr) -> list of (x, y, w, h), every face it finds (largest first)."""
    casc = _load_cascade(cascade_path)

    def detect(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = casc.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_size, min_size))
        return sorted((tuple(int(v) for v in b) for b in faces), key=lambda b: -b[2] * b[3])
    return detect


def haar_detector(min_size: int = 24, cascade_path=None):
    """OpenCV's frontal-face cascade. Returns detect(frame_bgr) -> (x, y, w, h) of the largest face, or None."""
    casc = _load_cascade(cascade_path)

    def detect(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = casc.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_size, min_size))
        return None if len(faces) == 0 else tuple(int(v) for v in max(faces, key=lambda b: b[2] * b[3]))
    return detect


class FallbackLandmarks:
    """Wraps a landmark function. `used` counts frames where only the fallback found the face."""

    def __init__(self, base_fn, detect_fn=None, context: float = 2.0, zoom_side: int = 320):
        self.base_fn, self.detect_fn = base_fn, detect_fn or haar_detector()
        self.context, self.zoom_side, self.used = context, zoom_side, 0

    def __call__(self, frame):
        pts = self.base_fn(frame)
        if pts is not None:
            return pts
        box = self.detect_fn(frame)
        if box is None:
            return None
        H, W = frame.shape[:2]
        x, y, w, h = box
        side = max(w, h) * self.context
        cx, cy = x + w / 2, y + h / 2
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x1, y1 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        scale = self.zoom_side / max(crop.shape[:2])
        zoomed = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
        pts = self.base_fn(zoomed)                       # a false detection is rejected here: no landmarks, no face
        if pts is None:
            return None
        self.used += 1
        return np.asarray(pts, float) / scale + np.array([x0, y0], float)
