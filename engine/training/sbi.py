"""Self-blended images (SBI): fakes synthesised from ONE real face, so a detector can be trained on real faces alone.

Idea from Shiohara and Yamasaki (CVPR 2022): take a real face, make a slightly altered copy of it (colour and sharpness changes, a small shift
and rescale), and blend the copy back over the original through a soft, deformed face-shaped mask. The result carries the typical traces of a
face swap (a blending boundary, colour and frequency mismatch) without using any real fake video, so it may teach a detector what faking looks
like in general and not what one generator's output looks like. This is our own simplified implementation on 224x224 face crops with
MediaPipe landmarks; it is not their code and will not reproduce their numbers exactly."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

BLEND_RATIOS = (0.25, 0.5, 0.75, 1.0)


def face_mask(landmarks, shape) -> np.ndarray:
    """Float mask (H, W) with 1 inside the convex hull of the landmarks (pixel coordinates)."""
    h, w = shape[:2]
    pts = np.clip(np.round(np.asarray(landmarks, float)), 0, np.array([w - 1, h - 1])).astype(np.int32)
    mask = np.zeros((h, w), np.float32)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts), 1.0)
    return mask


def deform_mask(mask: np.ndarray, rng) -> np.ndarray:
    """Randomly erode the mask a little, bend it with a smooth displacement field, and soften its edge with two Gaussian blurs."""
    h, w = mask.shape
    k = int(rng.choice([0, 0, 3, 5, 9]))
    if k:
        mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    sigma, alpha = rng.uniform(8, 20), rng.uniform(4, 14)
    fields = []
    for _ in range(2):
        d = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma)
        fields.append(d / (np.abs(d).max() + 1e-6) * alpha)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mask = cv2.remap(mask, gx + fields[0], gy + fields[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    for _ in range(2):
        kk = int(rng.choice([5, 9, 15, 21, 27]))
        mask = cv2.GaussianBlur(mask, (kk, kk), 0)
    return np.clip(mask, 0.0, 1.0)


def color_aug(img: np.ndarray, rng) -> np.ndarray:
    """Per-channel shift, brightness and contrast change, small hue and saturation change (uint8 RGB in and out)."""
    x = img.astype(np.float32) + rng.uniform(-20, 20, 3).astype(np.float32)
    x = (x - 128.0) * rng.uniform(0.85, 1.15) + 128.0 + rng.uniform(-15, 15)
    hsv = cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + int(rng.integers(-8, 9))) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.8, 1.2), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def freq_aug(img: np.ndarray, rng) -> np.ndarray:
    """Either blur by down- and up-scaling, or sharpen with an unsharp mask (a change in the high-frequency content)."""
    h, w = img.shape[:2]
    if rng.random() < 0.5:
        s = rng.uniform(0.6, 0.95)
        small = cv2.resize(img, (max(int(w * s), 8), max(int(h * s), 8)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    f = img.astype(np.float32)
    return np.clip(f + rng.uniform(0.5, 1.5) * (f - cv2.GaussianBlur(f, (0, 0), 2.0)), 0, 255).astype(np.uint8)


def shift_scale(img: np.ndarray, rng) -> np.ndarray:
    """Rescale by 0.92 to 1.08 and translate by up to 4% so the copy no longer lines up exactly with the original."""
    h, w = img.shape[:2]
    s = rng.uniform(0.92, 1.08)
    tx, ty = rng.uniform(-0.04, 0.04, 2) * np.array([w, h])
    M = np.array([[s, 0, (1 - s) * w / 2 + tx], [0, s, (1 - s) * h / 2 + ty]], np.float32)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def make_sbi(img: np.ndarray, landmarks, rng, ratio: float | None = None, target_aug_prob: float = 0.5) -> np.ndarray:
    """One self-blended image from a real uint8 RGB face crop and its landmarks (pixel coordinates in the crop)."""
    mask = deform_mask(face_mask(landmarks, img.shape), rng)
    r = float(rng.choice(BLEND_RATIOS)) if ratio is None else float(ratio)
    mask = (mask * r)[..., None]
    target = color_aug(img, rng) if rng.random() < target_aug_prob else img
    source, mode = img, int(rng.integers(0, 3))                 # 0 colour, 1 frequency, 2 both
    if mode in (0, 2):
        source = color_aug(source, rng)
    if mode in (1, 2):
        source = freq_aug(source, rng)
    source = shift_scale(source, rng)
    out = mask * source.astype(np.float32) + (1.0 - mask) * target.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


class SBISource:
    """Behaves like an array of 2N uint8 crops: rows 0..N-1 are the real crops, rows N..2N-1 are self-blended copies made on the fly
    (a new random blend every time a row is read). It supports len() and indexing with an index array, which is all fine_tune needs."""

    def __init__(self, crops: np.ndarray, landmarks: np.ndarray, seed: int = 0):
        self.crops, self.lm, self.n = crops, landmarks, len(crops)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return 2 * self.n

    def __getitem__(self, idx) -> np.ndarray:
        idx = np.atleast_1d(np.asarray(idx))
        out = np.empty((len(idx),) + self.crops.shape[1:], np.uint8)
        for k, i in enumerate(idx):
            i = int(i)
            out[k] = self.crops[i] if i < self.n else make_sbi(self.crops[i - self.n], self.lm[i - self.n], self.rng)
        return out


class ConcatSource:
    """Several array-like sources read as one (for example SBI crops followed by ordinary FaceForensics++ crops)."""

    def __init__(self, *parts):
        self.parts = parts
        self.offsets = np.cumsum([0] + [len(p) for p in parts])

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def __getitem__(self, idx) -> np.ndarray:
        idx = np.atleast_1d(np.asarray(idx))
        out = None
        for j, part in enumerate(self.parts):
            sel = np.where((idx >= self.offsets[j]) & (idx < self.offsets[j + 1]))[0]
            if len(sel) == 0:
                continue
            sub = part[idx[sel] - self.offsets[j]]
            if out is None:
                out = np.empty((len(idx),) + sub.shape[1:], np.uint8)
            out[sel] = sub
        return out


def sbi_meta(groups, uids, split: str = "train") -> pd.DataFrame:
    """Metadata for an SBISource: N real rows (label 0) followed by N self-blended rows (label 1)."""
    groups, uids = list(groups), list(uids)
    n = len(groups)
    return pd.DataFrame({"uid": [f"{u}#real" for u in uids] + [f"{u}#sbi" for u in uids], "label": [0] * n + [1] * n,
                         "group": groups + groups, "method": ["real"] * n + ["sbi"] * n, "split": split})


def validation_set(crops: np.ndarray, landmarks: np.ndarray, seed: int = 1234):
    """A FIXED validation set: every real crop and one self-blended copy of it. Each crop is its own 'video', so the AUC is per crop.
    Epochs can be chosen on this without ever looking at a real fake video."""
    src = SBISource(crops, landmarks, seed)
    X = src[np.arange(len(src))]
    n = len(crops)
    meta = pd.DataFrame({"uid": [f"real{i}" for i in range(n)] + [f"sbi{i}" for i in range(n)], "label": [0] * n + [1] * n,
                         "group": list(range(n)) * 2, "method": ["real"] * n + ["sbi"] * n, "split": "val"})
    return X, meta
