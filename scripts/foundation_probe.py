r"""Do general-purpose image features generalise to other datasets better than our fine-tuned ResNet-18?  Needs PyTorch, the FaceForensics++
crops (scripts/extract_frame_features.py) and cached external crops (scripts/cache_external_crops.py).
  pip install open_clip_torch                       # only for the clip_b16 backbone; others work without it
  python scripts/foundation_probe.py --smoke        # tiny run first
  python scripts/foundation_probe.py --external celebdf_img dfd_img
Each backbone is used frozen. A logistic regression is fitted on FaceForensics++ training crops, its strength chosen on FaceForensics++ validation
only, then scored on FaceForensics++ validation and test and on every external set. Embeddings are cached under cache/probe/, so a re-run is quick."""
import argparse
from pathlib import Path

import pandas as pd

from engine.training.ext_crops import load_external_crops
from engine.training.finetune import load_split_crops
from engine.training.foundation_probe import BACKBONES, make_embedder, run_probe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/FaceForensics")
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--cache", default="cache/ff")
    ap.add_argument("--ext-cache", default="cache/external_crops")
    ap.add_argument("--probe-cache", default="cache/probe")
    ap.add_argument("--external", nargs="+", default=["celebdf_img", "dfd_img"])
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=list(BACKBONES))
    ap.add_argument("--ext-limit", type=int, default=0)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    maxv = 0
    if a.smoke:
        maxv, a.ext_limit, a.boot, a.backbones = 12, 10, 30, a.backbones[:1]
    print("loading crops ...")
    data = {}
    for split in ("train", "val", "test"):
        data[f"ff_{split}"] = load_split_crops(a.root, a.compression, a.cache, [split], maxv)
    for name in a.external:
        data[name] = load_external_crops(a.ext_cache, name, 4, a.ext_limit)
    for k, (X, m) in data.items():
        u = m.drop_duplicates("uid")
        print(f"  {k}: {len(u)} videos ({int((u.label == 0).sum())} real, {int((u.label == 1).sum())} fake), {len(X)} crops")
    cache = None if a.smoke else a.probe_cache
    R = run_probe(a.backbones, make_embedder, data, n_boot=a.boot, cache_dir=cache)
    if R.empty:
        raise SystemExit("no backbone could be loaded")
    out = Path(a.cache) / f"foundation_probe_{a.compression}{'_smoke' if a.smoke else ''}.csv"
    R.to_csv(out, index=False)
    show = R[["backbone", "dim", "best_C"] + [c for c in R.columns if c.endswith("_auc")]].copy()
    for c in [c for c in show.columns if c.endswith("_auc")]:
        show[c] = show[c].map("{:.3f}".format)
    pd.set_option("display.width", 200)
    print("\nvideo-level AUC of a frozen backbone + logistic regression (fitted on FaceForensics++ training crops only)\n" + show.to_string(index=False))
    print(f"\nsaved to {out}. Compare with the fine-tuned ResNet-18: FaceForensics++ test about 0.97, DeepFakeDetection about 0.84-0.86, Celeb-DF about 0.68-0.70.")


if __name__ == "__main__":
    main()
