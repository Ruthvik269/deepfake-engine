"""Trained artifacts needed at inference time: CNN weights per compression level, a quality-level classifier,
frequency models, calibrators and reference performance. Built by engine/bundle_builder.py."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

RANGE_COLS = ["q_sharpness", "q_blockiness", "q_crop_px", "q_bitrate_kbps", "q_height", "q_fps"]
LOG_COLS = {"q_sharpness", "q_crop_px", "q_bitrate_kbps"}          # heavy-tailed: compare on a log scale
Z_LIMIT = 4.0


def _tx(col: str, v: float) -> float:
    return float(np.log1p(max(v, 0.0))) if col in LOG_COLS else float(v)


def level_stats_from(df) -> dict:
    """Mean and std of each measure (transformed) for one compression level's training videos."""
    out = {}
    for c in RANGE_COLS:
        x = np.array([_tx(c, v) for v in df[c].dropna().values])
        m = float(x.mean())
        floor = 0.05 if c in LOG_COLS else max(0.05 * abs(m), 0.01)    # a constant column must not make everything look strange
        out[c] = {"mean": m, "std": max(float(x.std()), floor)}
    return out


def familiarity_z(q: dict, stats: dict) -> dict:
    """|z| per measure against one level's statistics (inf if a measure is missing)."""
    z = {}
    for c in RANGE_COLS:
        v = q.get(c)
        z[c] = float("inf") if v is None or not np.isfinite(v) else abs(_tx(c, v) - stats[c]["mean"]) / stats[c]["std"]
    return z


def logit(p, eps: float = 1e-4):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


class Bundle:
    def __init__(self, d: dict, directory):
        self.d, self.dir = d, Path(directory)
        self.levels = list(d["levels"])
        f = self.dir / "overrides.json"                       # written by scripts/recalibrate_threshold.py apply
        self.overrides = json.loads(f.read_text()) if f.exists() else {}

    @classmethod
    def load(cls, directory):
        f = Path(directory) / "bundle.joblib"
        if not f.exists():
            raise FileNotFoundError(f"{f} not found; build it with scripts/build_bundle.py")
        return cls(joblib.load(f), directory)

    @property
    def arch(self) -> str:
        """The network the CNN weights belong to. Bundles built before this was recorded are ResNet-18."""
        return self.d.get("arch", "resnet18")

    def cnn_path(self, level: str) -> Path:
        return self.dir / self.d["cnn_files"][level]

    def detect_level(self, q: dict) -> tuple[str, float]:
        x = np.array([[q.get(c, np.nan) for c in self.d["quality_cols"]]], float)
        p = self.d["quality_clf"].predict_proba(x)[0]
        i = int(np.argmax(p))
        return self.levels[i], float(p[i])

    def out_of_range(self, q: dict) -> list[str]:
        """Measurements that are unusual for FaceForensics++ video at the nearest compression level."""
        stats = self.d.get("level_stats")
        if stats is None:                                              # bundles built before this check existed
            return []
        best = min(self.levels, key=lambda lv: max(familiarity_z(q, stats[lv]).values()))
        z = familiarity_z(q, stats[best])
        limit = self.d["z_limits"][best]
        if max(z.values()) <= limit:
            return []
        return [f"{c.replace('q_', '')} is unusual for the training videos ({'could not be measured' if not np.isfinite(v) else f'z = {v:.1f}'})"
                for c, v in z.items() if v > limit]

    def familiarity(self, q: dict) -> dict | None:
        """Nearest compression level and the z-score of every measure against it (None for bundles without statistics)."""
        stats = self.d.get("level_stats")
        if stats is None:
            return None
        best = min(self.levels, key=lambda lv: max(familiarity_z(q, stats[lv]).values()))
        z = familiarity_z(q, stats[best])
        worst = max(z, key=z.get)
        return {"nearest_level": best, "z": {k.replace("q_", ""): v for k, v in z.items()}, "limit": float(self.d["z_limits"][best]),
                "largest": worst.replace("q_", "")}

    def small_face(self, level: str, crop_px: float | None):
        """Training-face 10th percentile if this face is smaller than 90% of the training faces at this level, else None."""
        p10 = self.d.get("crop_px_p10", {}).get(level)
        return p10 if (p10 is not None and crop_px is not None and np.isfinite(crop_px) and crop_px < p10) else None

    def calibrate(self, level: str, raw: float) -> float:
        c = self.d["calibrators"][level]
        z = c["a"] * logit(raw) + c["b"]
        return float(np.clip(1 / (1 + np.exp(-z)), 1e-3, 1 - 1e-3))     # never report exactly 0 or 1

    def threshold(self, level: str) -> float:
        ov = self.overrides.get("thresholds", {})
        return float(ov[level]) if level in ov else float(self.d["calibrators"][level]["threshold"])

    def threshold_source(self, level: str) -> str:
        """'default' (chosen on FaceForensics++ validation) or a description of the domain override."""
        return f"override: {self.overrides.get('note', 'domain-specific threshold')}" if level in self.overrides.get("thresholds", {}) else "default"

    def band(self, level: str, score: float):
        """('high' | 'uncertain' | 'low', reference rates) or None for bundles built before bands existed."""
        b = self.d.get("bands", {}).get(level)
        if b is None:
            return None
        name = "high" if score >= b["t_high"] else "low" if score < b["t_low"] else "uncertain"
        return name, b

    @property
    def meta(self) -> dict:
        return self.d["meta"]
