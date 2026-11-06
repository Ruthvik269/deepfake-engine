r"""Does more training data, or degraded training crops, help on other datasets?  Needs PyTorch, the FaceForensics++ crops
(scripts/extract_frame_features.py) and cached external crops (scripts/cache_external_crops.py).
  python scripts/generalization_experiment.py --smoke                                   # tiny run first
  python scripts/generalization_experiment.py --variants none --fractions 0.25 0.5 1.0  # does more data help?
  python scripts/generalization_experiment.py --variants none degrade --fractions 1.0 --seeds 3   # do degraded crops help? with error bars
Each run trains a fresh c23 ResNet-18 and scores it on the FaceForensics++ test videos and on every external set. Validation picks the epoch.
External sets are only scored, never used to choose anything. Results are saved after every run to cache/ff/generalization_c23_<tag>.csv (use --tag to keep runs apart)."""
import argparse
from pathlib import Path

import pandas as pd

from engine.training.augment import degrade_batch
from engine.training.ext_crops import load_external_crops
from engine.training.finetune import fine_tune, load_split_crops, predict
from engine.training.generalization import run_generalization, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/FaceForensics")
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--cache", default="cache/ff")
    ap.add_argument("--ext-cache", default="cache/external_crops")
    ap.add_argument("--external", nargs="+", default=["celebdf", "dfd"])
    ap.add_argument("--variants", nargs="+", default=["none", "degrade"], choices=["none", "degrade"])
    ap.add_argument("--fractions", type=float, nargs="+", default=[1.0])
    ap.add_argument("--seeds", type=int, default=1, help="number of seeds (0, 1, ...)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ext-limit", type=int, default=0, help="max videos per class of each external set (0 = all)")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--tag", default="run", help="name for the results file, so runs do not overwrite each other")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    maxv = 0
    if a.smoke:
        a.epochs, a.batch, a.fractions, a.seeds, maxv, a.ext_limit, a.boot = 1, 8, [1.0], 1, 12, 10, 30
    print("loading crops ...")
    Xtr, mtr = load_split_crops(a.root, a.compression, a.cache, ["train"], maxv)
    Xva, mva = load_split_crops(a.root, a.compression, a.cache, ["val"], maxv)
    Xte, mte = load_split_crops(a.root, a.compression, a.cache, ["test"], maxv)
    ext = {}
    for name in a.external:
        X, m = load_external_crops(a.ext_cache, name, 4, a.ext_limit)
        u = m.drop_duplicates("uid")
        print(f"external '{name}': {len(u)} videos ({int((u.label == 0).sum())} real, {int((u.label == 1).sum())} fake)")
        ext[name] = (X, m)
    print(f"FaceForensics++ {a.compression}: train {mtr.uid.nunique()} videos, val {mva.uid.nunique()}, test {mte.uid.nunique()}")
    variants = {"none": None, "degrade": lambda xb, rng: degrade_batch(xb, rng)}
    variants = {k: v for k, v in variants.items() if k in a.variants}

    def train_fn(X, m, Xv, mv, augment, seed):
        model, dev, _ = fine_tune(X, m, Xv, mv, a.epochs, a.batch, a.lr, seed=seed, augment=augment, log=lambda t: print("      " + t))
        return model, dev

    out = Path(a.cache) / f"generalization_{a.compression}_{a.tag}.csv"
    R = run_generalization(Xtr, mtr, Xva, mva, Xte, mte, ext, variants, a.fractions, list(range(a.seeds)), train_fn, predict, n_boot=a.boot,
                           on_row=lambda t: t.to_csv(out, index=False))
    S = summarize(R)
    show = S[["variant", "fraction", "seeds", "train_videos"]].copy()
    for c in [c.split("|")[0] for c in S.columns if c.endswith("|mean")]:
        label = c.replace("_auc", "").replace("ff_test", "FF++ test").replace("val", "FF++ val")
        show[label] = [f"{m:.3f}" if n == 1 else f"{m:.3f} ({lo:.3f}-{hi:.3f})" for m, lo, hi, n in zip(S[f"{c}|mean"], S[f"{c}|min"], S[f"{c}|max"], S.seeds)]
    pd.set_option("display.width", 220)
    print(f"\nAUC (mean, and range over seeds when there is more than one); saved to {out}\n" + show.to_string(index=False))
    print("\nExternal AUCs here use the raw c23-model score, so they differ a little from the engine's calibrated, routed AUC.")
    print("With one seed, differences of a few points are noise. Read the 'none' rows as the baseline.")


if __name__ == "__main__":
    main()
