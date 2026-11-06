"""Frozen-CNN embeddings of the cached face crops (one row per crop).
Run scripts/extract_frame_features.py first (it creates the crops). Needs PyTorch.
python scripts/extract_spatial_features.py --compression c23 --backbone resnet18
The first run downloads ImageNet weights. Output: cache/ff/spatial_<backbone>_<compression>.csv"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from engine.branches.spatial import embed_crops, load_backbone, sp_names
from engine.data import scan_videos

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **k):
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/FaceForensics")
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--backbone", default="resnet18", choices=["resnet18", "efficientnet_b0"])
    ap.add_argument("--cache", default="cache/ff")
    ap.add_argument("--limit-per-method", type=int, default=0)
    ap.add_argument("--min-found", type=int, default=4)
    a = ap.parse_args()

    df = scan_videos(a.root, a.compression)
    if a.limit_per_method:
        df = pd.concat([g.sample(min(len(g), a.limit_per_method), random_state=0)
                        for _, g in df.groupby("method")]).sort_values("path")
    cdir = Path(a.cache) / "crops" / a.compression
    edir = Path(a.cache) / "emb" / a.backbone / a.compression
    edir.mkdir(parents=True, exist_ok=True)
    model = dev = dim = None
    rows, missing = [], 0
    for r in tqdm(list(df.itertuples()), desc="videos"):
        cfile = cdir / f"{r.method}__{r.video_id}.npz"
        efile = edir / f"{r.method}__{r.video_id}.npy"
        if not cfile.exists():
            missing += 1
            continue
        if efile.exists():
            emb = np.load(efile)
        else:
            crops = np.load(cfile, allow_pickle=True)["crops"]
            if len(crops) < a.min_found:
                continue
            if model is None:
                model, dev, dim = load_backbone(a.backbone)
                print(f"backbone {a.backbone} on {dev}")
            emb = embed_crops(crops, model, dev)
            np.save(efile, emb)
        if len(emb) < a.min_found:
            continue
        meta = dict(uid=r.uid, video_id=r.video_id, method=r.method, label=r.label, split=r.split,
                    group=r.group, compression=r.compression)
        names = sp_names(emb.shape[1])
        for k in range(len(emb)):
            rows.append({**meta, "crop": k, **dict(zip(names, emb[k]))})
    out = pd.DataFrame(rows)
    path = Path(a.cache) / f"spatial_{a.backbone}_{a.compression}.csv"
    out.to_csv(path, index=False, float_format="%.4f")
    print(f"\nsaved {len(out)} crops from {out.uid.nunique() if len(out) else 0} videos to {path}")
    if missing:
        print(f"{missing} videos had no cached crops (run extract_frame_features.py first)")


if __name__ == "__main__":
    main()
