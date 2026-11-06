"""How scores from another dataset fall into the bands that were fixed on FaceForensics++ validation data."""
from __future__ import annotations

import pandas as pd


def band_occupancy(df: pd.DataFrame, t_low: float, t_high: float) -> pd.DataFrame:
    """df: label (0 real, 1 fake) and score (the engine's calibrated score). Share of real and fake videos in each band."""
    band = pd.Series("uncertain", index=df.index)
    band[df.score >= t_high] = "high"
    band[df.score < t_low] = "low"
    rows = []
    for cls, name in ((0, "real"), (1, "fake")):
        x = band[df.label == cls]
        rows.append({"class": name, "videos": int(len(x)), **{b: float((x == b).mean()) if len(x) else float("nan") for b in ("high", "uncertain", "low")}})
    return pd.DataFrame(rows)
