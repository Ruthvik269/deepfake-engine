"""Frame-level cues for FaceForensics++: face crops -> frequency features + video-quality measurements.
python scripts/extract_frame_features.py --root data/FaceForensics --compression c23 --limit-per-method 10
Crops are cached losslessly in cache/ff/crops/<compression>/ (about 1 MB per video); re-running is safe."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from engine.branches.frequency import FREQ_NAMES, crops_features
from engine.branches.quality import video_quality
from engine.data import scan_videos
from engine.preprocess.crops import extract_face_crops

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **k):
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/FaceForensics")
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--min-found", type=int, default=4, help="skip videos with fewer face crops")
    ap.add_argument("--limit-per-method", type=int, default=0)
    ap.add_argument("--cache", default="cache/ff")
    ap.add_argument("--tracker", choices=["image", "video"], default="image", help="how faces are found in the sampled frames (image: each frame on its own)")
    a = ap.parse_args()

    df = scan_videos(a.root, a.compression)
    if df.empty:
        raise SystemExit("no videos found - check --root and --compression")
    if a.limit_per_method:
        df = pd.concat([g.sample(min(len(g), a.limit_per_method), random_state=0)
                        for _, g in df.groupby("method")]).sort_values("path")
    print(f"{len(df)} videos to process")
    cdir = Path(a.cache) / "crops" / a.compression
    cdir.mkdir(parents=True, exist_ok=True)
    extractor, rows, skipped = None, [], []
    for r in tqdm(list(df.itertuples()), desc="videos"):
        npz = cdir / f"{r.method}__{r.video_id}.npz"
        try:
            if npz.exists():
                d = np.load(npz, allow_pickle=True)
                crops, quals, info = d["crops"], list(d["quals"]), d["info"].item()
            else:
                if extractor is None:
                    from engine.preprocess.face import FaceROIExtractor
                    extractor = FaceROIExtractor(image_mode=(a.tracker == "image"))
                crops, quals, info = extract_face_crops(r.path, a.frames, a.size, landmark_fn=extractor.landmarks)
                np.savez_compressed(npz, crops=crops, quals=np.array(quals, dtype=object), info=np.array(info, dtype=object))
            if len(crops) < a.min_found:
                skipped.append((r.uid, f"only {len(crops)} face crops"))
                continue
            f = dict(zip(FREQ_NAMES, crops_features(crops)))
            q = video_quality(quals, r.path, info["height"], info["fps"], info["n_frames"])
            rows.append({"path": r.path, "uid": r.uid, "video_id": r.video_id, "method": r.method, "label": r.label,
                         "split": r.split, "group": r.group, "compression": r.compression,
                         "n_crops": len(crops), **f, **q})
        except Exception as e:
            skipped.append((r.uid, str(e)[:70]))
    out = pd.DataFrame(rows)
    path = Path(a.cache) / f"frame_features_{a.compression}.csv"
    out.to_csv(path, index=False)
    print(f"\nsaved {len(out)} videos to {path}")
    if len(out):
        print(out.groupby(["method"]).size().rename("videos").to_frame().T.to_string())
    if skipped:
        print(f"\n{len(skipped)} videos skipped, e.g.: {skipped[:3]}")


if __name__ == "__main__":
    main()
