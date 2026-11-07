r"""Train a ResNet-18 on self-blended images: real faces against fakes synthesised from those same real faces. No fake video is used for training.
  python scripts/prepare_real_faces.py                       # once
  python scripts/train_sbi.py --smoke                        # tiny run first
  python scripts/train_sbi.py --external celebdf_img dfd_img
  python scripts/train_sbi.py --with-ff --name sbi_ff        # variant: also train on the ordinary FaceForensics++ training crops
The epoch is chosen on a FIXED validation set of real validation faces and self-blended copies of them, so no real fake video influences the choice.
The model is then only SCORED on FaceForensics++ validation and test and on the external sets. Results: cache/sbi/results_<name>.csv."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from engine.training.ext_crops import load_external_crops
from engine.training.finetune import fine_tune, load_split_crops, predict
from engine.training.generalization import score_sets
from engine.training.sbi import ConcatSource, SBISource, sbi_meta, validation_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="cache/sbi")
    ap.add_argument("--root", default="data/FaceForensics")
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--cache", default="cache/ff")
    ap.add_argument("--ext-cache", default="cache/external_crops")
    ap.add_argument("--external", nargs="+", default=["celebdf_img", "dfd_img"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--with-ff", action="store_true", help="also train on the ordinary FaceForensics++ training crops (real and fake)")
    ap.add_argument("--name", default="sbi")
    ap.add_argument("--ext-limit", type=int, default=0)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    tr, va = np.load(Path(a.prep) / "real_train.npz"), np.load(Path(a.prep) / "real_val.npz")
    crops, lms, uids, groups = tr["crops"], tr["landmarks"], tr["uid"], tr["group"]
    vcrops, vlms = va["crops"], va["landmarks"]
    maxv = 0
    if a.smoke:
        crops, lms, uids, groups, vcrops, vlms = crops[:60], lms[:60], uids[:60], groups[:60], vcrops[:30], vlms[:30]
        a.epochs, a.batch, a.boot, a.ext_limit, maxv = 1, 8, 30, 10, 12
    n_videos = len({str(u).split("#")[0] for u in uids})
    print(f"real training crops: {len(crops)} from {n_videos} videos; validation crops: {len(vcrops)}")
    src = SBISource(crops, lms, seed=a.seed)
    meta = sbi_meta(groups.tolist(), uids.tolist())
    Xva, mva = validation_set(vcrops, vlms)
    Xtr = src
    if a.with_ff:
        Xff, mff = load_split_crops(a.root, a.compression, a.cache, ["train"], maxv)
        Xtr = ConcatSource(src, Xff)
        meta = pd.concat([meta, mff[["uid", "label", "group", "method", "split"]]], ignore_index=True)
        print(f"plus {len(Xff)} FaceForensics++ training crops")
    model, dev, hist = fine_tune(Xtr, meta, Xva, mva, a.epochs, a.batch, a.lr, seed=a.seed, log=lambda t: print("   " + t))
    import torch
    mdir = Path(a.prep) / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), mdir / f"resnet18_{a.name}.pt")
    data = {f"ff_{s}": load_split_crops(a.root, a.compression, a.cache, [s], maxv) for s in ("val", "test")}
    for name in a.external:
        data[name] = load_external_crops(a.ext_cache, name, 4, a.ext_limit)
    R = score_sets(model, dev, data, predict, n_boot=a.boot)
    out = Path(a.prep) / f"results_{a.name}{'_smoke' if a.smoke else ''}.csv"
    R.to_csv(out, index=False)
    show = R.copy()
    show["auc"] = [f"{m:.3f} ({lo:.3f}-{hi:.3f})" for m, lo, hi in zip(R.auc, R.ci_low, R.ci_high)]
    for c in [c for c in show.columns if c.startswith("caught")]:
        show[c] = show[c].map("{:.0%}".format)
    pd.set_option("display.width", 200)
    print("\nvideo-level results of the model " + ("trained on self-blended images plus FaceForensics++" if a.with_ff else "trained on self-blended images only") + "\n"
          + show.drop(columns=["ci_low", "ci_high"]).to_string(index=False))
    print(f"\nsaved to {out}. Reference, the fine-tuned ResNet-18 trained on FaceForensics++ fakes: FF++ test about 0.96-0.97, DeepFakeDetection about 0.84-0.86, Celeb-DF about 0.68-0.70 (raw score).")


if __name__ == "__main__":
    main()
