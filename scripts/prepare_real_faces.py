r"""Collect real face crops and their landmarks from the FaceForensics++ REAL videos, for self-blended-image training.
  python scripts/prepare_real_faces.py --smoke        # a few videos first
  python scripts/prepare_real_faces.py
Only the training and validation real videos are used (never the test split, never a fake video). For each video it samples frames, cuts the
same 224x224 face crops as the rest of the project, and runs the landmark model again on each crop so a blending mask can be drawn on it.
Saved to cache/sbi/real_train.npz and real_val.npz. Needs MediaPipe and the real videos on disk (not empty placeholders)."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from engine.data.faceforensics import scan_videos
from engine.external import require_real_videos
from engine.preprocess.crops import extract_face_crops

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **k):
        return x

N_POINTS = 468


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/FaceForensics")
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--out", default="cache/sbi")
    ap.add_argument("--frames", type=int, default=24, help="frames sampled per video")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    df = scan_videos(a.root, a.compression)
    real = df[(df.label == 0) & (df.split.isin(["train", "val"]))].sort_values("uid")
    if a.smoke:
        real = real.groupby("split").head(4)
    require_real_videos(real.path)
    from engine.preprocess.face import FaceROIExtractor
    landmark_fn = FaceROIExtractor(image_mode=True).landmarks
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        crops, lms, uids, groups = [], [], [], []
        part = real[real.split == split]
        for r in tqdm(list(part.itertuples()), desc=f"{split} videos"):
            try:
                c, _, _ = extract_face_crops(r.path, a.frames, 224, landmark_fn=landmark_fn)
            except Exception as e:
                print(f"skipped {r.uid}: {str(e)[:80]}")
                continue
            for k, crop in enumerate(c):
                pts = landmark_fn(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))              # landmarks in the crop's own coordinates
                if pts is None or len(pts) < N_POINTS:
                    continue
                crops.append(crop)
                lms.append(np.asarray(pts, np.float32)[:N_POINTS])
                uids.append(f"{r.uid}#{k}")
                groups.append(r.group)
        if not crops:
            raise SystemExit(f"no usable face crops for the {split} split")
        np.savez_compressed(out / f"real_{split}.npz", crops=np.array(crops, np.uint8), landmarks=np.array(lms, np.float32),
                            uid=np.array(uids), group=np.array(groups))
        print(f"{split}: {len(crops)} crops from {part.uid.nunique()} real videos saved to {out / f'real_{split}.npz'}")


if __name__ == "__main__":
    main()
