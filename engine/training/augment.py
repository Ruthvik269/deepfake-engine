"""Training-time image degradations: random downscale-then-upscale, blur, noise and JPEG compression.

Why: a detector trained on one dataset's clean crops can latch onto that dataset's exact quality. Degrading a share of the training crops
at random asks the model to look for manipulation traces that survive lower quality. Whether this helps on other datasets is an
experiment, not a promise. Each degradation is applied independently with its own probability, so many crops stay untouched."""
from __future__ import annotations

import cv2
import numpy as np


def _scale(img, rng):
    h, w = img.shape[:2]
    f = rng.uniform(0.35, 0.8)
    small = cv2.resize(img, (max(int(w * f), 8), max(int(h * f), 8)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _blur(img, rng):
    return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.6))


def _noise(img, rng):
    noise = rng.normal(0.0, rng.uniform(1.0, 6.0), img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _jpeg(img, rng):
    quality = int(rng.integers(25, 86))
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return img
    return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


# (name, function, probability); compression comes last, as it would after resizing and noise in a real pipeline
OPS = (("scale", _scale, 0.4), ("blur", _blur, 0.3), ("noise", _noise, 0.3), ("jpeg", _jpeg, 0.4))


def degrade_batch(xb: np.ndarray, rng, scale: float = 1.0) -> np.ndarray:
    """xb: (B, H, W, 3) uint8 RGB. Returns a degraded copy. scale multiplies every probability (0 = leave all crops untouched)."""
    out = np.empty_like(xb)
    for i in range(len(xb)):
        img = xb[i]
        for _, fn, p in OPS:
            if rng.random() < min(1.0, p * scale):
                img = fn(img, rng)
        out[i] = img
    return out
