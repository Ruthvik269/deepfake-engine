"""Shared interface: every cue branch takes a WindowData and returns a BranchOutput.

Keeping this interface identical across branches lets us add or drop a branch
without touching the fusion code.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class WindowData:
    rgb_traces: np.ndarray           # (T, R, 3) mean RGB per ROI per frame (may contain NaN)
    fs: float                        # true frame rate
    roi_names: list[str]
    video_id: str = ""
    subject_id: str = ""             # used for person-grouped splits (GroupKFold)
    start_s: float = 0.0
    valid_fraction: float = 1.0      # fraction of frames with a detected face
    audio: np.ndarray | None = None  # reserved for the lip-sync branch
    crops: np.ndarray | None = None  # (K, H, W, 3) uint8 face crops, used by the frequency / spatial cues
    landmarks: np.ndarray | None = None


@dataclass
class BranchOutput:
    name: str
    feature_names: list[str]
    features: np.ndarray             # (n_features,)
    confidence: float                # 0..1, how much this cue should be trusted
    extras: dict = field(default_factory=dict)

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.feature_names, map(float, self.features)))


class Branch(ABC):
    name: str = "branch"

    @abstractmethod
    def extract(self, window: WindowData) -> BranchOutput:
        ...
