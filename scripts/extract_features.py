"""Index FaceForensics++, extract (and cache) face-ROI colour traces, compute rPPG window features.
python scripts/extract_features.py --root data/FaceForensics --compression c23 --limit-per-method 20
Re-running is safe: finished videos are read from cache/ff/traces."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from engine.data import scan_videos
from engine.features.rppg_windows import video_window_features

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    def tqdm(x, **k):
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/FaceForensics")
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--limit-per-method", type=int, default=0, help="0 = all videos on disk")
    ap.add_argument("--win", type=float, default=10.0)
    ap.add_argument("--hop", type=float, default=5.0)
    ap.add_argument("--cache", default="cache/ff")
    a = ap.parse_args()

    df = scan_videos(a.root, a.compression)
    if df.empty:
        raise SystemExit("no videos found - check --root and --compression")
    print(f"found {len(df)} videos ({df.attrs.get('skipped', 0)} not in any split, ignored)")
    print(df.groupby(["method", "split"]).size().unstack(fill_value=0))
    if a.limit_per_method:
        df = pd.concat([g.sample(min(len(g), a.limit_per_method), random_state=0)
                        for _, g in df.groupby("method")]).sort_values("path")
        print(f"\nusing {len(df)} videos after --limit-per-method {a.limit_per_method}")

    tdir = Path(a.cache) / "traces" / a.compression
    tdir.mkdir(parents=True, exist_ok=True)
    extractor, rows, failed, stats = None, [], [], []
    for r in tqdm(list(df.itertuples()), desc="videos"):
        npz = tdir / f"{r.method}__{r.video_id}.npz"
        try:
            if npz.exists():
                d = np.load(npz); traces, valid, fps = d["traces"], d["valid"], float(d["fps"])
            else:
                if extractor is None:
                    from engine.preprocess.face import FaceROIExtractor
                    extractor = FaceROIExtractor()
                traces, valid, fps = extractor.process_video(r.path)
                if len(traces) == 0:
                    raise IOError("no frames read")
                np.savez(npz, traces=traces, valid=valid, fps=fps)
            feats = video_window_features(traces, valid, fps, a.win, a.hop)
            for f in feats:
                rows.append({"path": r.path, "uid": r.uid, "video_id": r.video_id, "method": r.method,
                             "label": r.label, "split": r.split, "group": r.group,
                             "compression": r.compression, **f})
            stats.append(dict(uid=r.uid, video_id=r.video_id, method=r.method, split=r.split,
                              frames=len(traces), fps=round(fps, 2), seconds=round(len(traces) / fps, 1),
                              face_found=round(float(np.mean(valid)), 3), windows=len(feats)))
        except Exception as e:  # keep going; report at the end
            failed.append((r.video_id, r.method, str(e)[:80]))
    out = pd.DataFrame(rows)
    out_path = Path(a.cache) / f"rppg_features_{a.compression}.csv"
    out.to_csv(out_path, index=False)
    st = pd.DataFrame(stats)
    st.to_csv(Path(a.cache) / f"video_stats_{a.compression}.csv", index=False)
    print(f"\nsaved {len(out)} windows from {out.uid.nunique() if len(out) else 0} videos to {out_path}")
    if len(st):
        print("\nper-method summary (face_found = share of frames with a face):")
        print(st.groupby("method").agg(videos=("uid", "count"),
                                       with_windows=("windows", lambda w: int((w > 0).sum())),
                                       face_found=("face_found", "mean"),
                                       seconds=("seconds", "mean"),
                                       fps=("fps", "mean")).round(2))
        dropped = st[st.windows == 0]
        if len(dropped):
            print(f"\n{len(dropped)} videos produced no windows, e.g.:")
            print(dropped.head(8).to_string(index=False))
    if failed:
        print(f"\n{len(failed)} videos failed, e.g.: {failed[:3]}")


if __name__ == "__main__":
    main()
