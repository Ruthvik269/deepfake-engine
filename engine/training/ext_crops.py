"""Cache face crops of an external test set (same face finding as the engine) so any number of models can be scored on it later."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from engine.external import group_of


def _key(path) -> str:
    return hashlib.md5(str(path).encode("utf-8")).hexdigest()[:12]


def cache_crops(files: pd.DataFrame, out_dir, crops_fn, log=print, save_every: int = 25) -> pd.DataFrame:
    """files: columns path, label. crops_fn(path) -> (crops uint8 (n, 224, 224, 3), number of frames found only by the fallback detector).
    One .npz per video plus index.csv. Resumable: a video that is already cached is not processed again."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    idx_file = out / "index.csv"
    done = {r["key"]: r for r in pd.read_csv(idx_file).to_dict("records")} if idx_file.exists() else {}
    rows = []
    for n, r in enumerate(files.itertuples(index=False), 1):
        key = _key(r.path)
        if key in done and (out / f"{key}.npz").exists():
            rows.append({**done[key], "label": int(r.label)})
            continue
        base = dict(key=key, path=str(r.path), label=int(r.label), group=group_of(str(r.path)))
        try:
            crops, via = crops_fn(r.path)
            np.savez_compressed(out / f"{key}.npz", crops=crops)
            rows.append({**base, "found": int(len(crops)), "via_fallback": int(via), "status": "ok" if len(crops) else "no_face"})
        except Exception as e:
            rows.append({**base, "found": 0, "via_fallback": 0, "status": f"failed: {type(e).__name__}: {str(e)[:100]}"})
        if n % save_every == 0:
            pd.DataFrame(rows).to_csv(idx_file, index=False)
            log(f"{n}/{len(files)} videos")
    df = pd.DataFrame(rows)
    df.to_csv(idx_file, index=False)
    return df


def load_external_crops(cache_dir, name: str, min_found: int = 4, limit_per_class: int = 0, seed: int = 0):
    """Return (crops (N, 224, 224, 3), meta with uid/label/group/method/split per crop) for the videos with at least min_found crops."""
    d = Path(cache_dir) / name
    if not (d / "index.csv").exists():
        raise FileNotFoundError(f"no cached crops for '{name}' in {d}; run scripts/cache_external_crops.py first")
    idx = pd.read_csv(d / "index.csv")
    idx = idx[(idx.status == "ok") & (idx.found >= min_found)]
    if limit_per_class:
        keep = []
        for lab in (0, 1):
            part = idx[idx.label == lab]
            if len(part) > limit_per_class:
                part = part.iloc[sorted(np.random.default_rng(seed).choice(len(part), limit_per_class, replace=False))]
            keep.append(part)
        idx = pd.concat(keep)
    crops, meta = [], []
    for r in idx.itertuples():
        c = np.load(d / f"{r.key}.npz")["crops"]
        crops.append(c)
        meta += [(r.path, int(r.label), r.group, "ext", name)] * len(c)
    if not crops:
        raise ValueError(f"no usable cached crops for '{name}'")
    return np.concatenate(crops), pd.DataFrame(meta, columns=["uid", "label", "group", "method", "split"])
