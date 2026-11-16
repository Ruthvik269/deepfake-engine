"""Fine-tune ResNet-18 on the cached face crops (official splits), then evaluate, optionally at another
compression level on the same videos.  Needs PyTorch; a GPU makes it much faster.
python scripts/finetune_spatial.py --smoke                  # tiny test run first
python scripts/finetune_spatial.py --epochs 4
python scripts/finetune_spatial.py --epochs 4 --eval-compression c40"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from engine.training.finetune import (auc_by_method, compare_levels, fine_tune, load_split_crops, predict,
                                      video_auc, video_table)


def main():
    sys.stdout.reconfigure(line_buffering=True)               # show progress at once, also when run by retrain_all.py
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/FaceForensics")
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--eval-compression", nargs="*", default=[], help="evaluate the trained model on these levels too")
    ap.add_argument("--train-also", nargs="*", default=[], help="also train on the train split at these compression levels")
    ap.add_argument("--cache", default="cache/ff")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check that everything works")
    ap.add_argument("--memmap", default=None, help="keep the training crops in a file in this folder instead of in RAM (for the full dataset)")
    ap.add_argument("--fresh", action="store_true", help="ignore an unfinished run's checkpoint and train from the beginning")
    a = ap.parse_args()
    if a.smoke:
        a.epochs, a.batch, maxv = 1, 8, 12
    else:
        maxv = 0

    print("loading crops ...")
    Xtr, mtr = load_split_crops(a.root, a.compression, a.cache, ["train"], maxv, memmap_dir=a.memmap)
    for extra in a.train_also:                               # mixed-level training: same videos at other levels
        Xe_, me_ = load_split_crops(a.root, extra, a.cache, ["train"], maxv)
        Xtr, mtr = np.concatenate([Xtr, Xe_]), pd.concat([mtr, me_], ignore_index=True)
    label = "+".join([a.compression] + a.train_also)
    Xva, mva = load_split_crops(a.root, a.compression, a.cache, ["val"], maxv)
    Xte, mte = load_split_crops(a.root, a.compression, a.cache, ["test"], maxv)
    print(f"crops: train {len(Xtr)}, val {len(Xva)}, test {len(Xte)}  "
          f"(train real/fake videos: {mtr[mtr.label == 0].uid.nunique()}/{mtr[mtr.label == 1].uid.nunique()})")
    import os
    import torch
    out = Path(a.cache)
    (out / "models").mkdir(parents=True, exist_ok=True)
    tag = "_smoke" if a.smoke else ""                        # a smoke run never overwrites the real weights or predictions
    ck = out / "models" / f"resnet18_{label}{tag}.ckpt"       # training state after every epoch: an interrupted run continues from it
    if a.fresh:
        ck.unlink(missing_ok=True)
    model, dev, hist = fine_tune(Xtr, mtr, Xva, mva, a.epochs, a.batch, a.lr, checkpoint=ck)
    wpath = out / "models" / f"resnet18_{label}{tag}.pt"
    torch.save(model.state_dict(), str(wpath) + ".partial")   # the weights are safe as soon as training ends
    os.replace(str(wpath) + ".partial", wpath)
    print(f"\ndevice: {dev}")
    vv, vt = video_table(mva, predict(model, Xva, dev)), video_table(mte, predict(model, Xte, dev))
    print(f"best-epoch validation video AUC: {video_auc(vv):.3f}")
    print(f"test video AUC:                  {video_auc(vt):.3f}   ({(vt.label == 0).sum()} real, {(vt.label == 1).sum()} fake videos)")
    print("test AUC real vs each method:", {k: round(v, 3) for k, v in auc_by_method(vt).items()})

    allv = pd.concat([vv, vt]); allv["trained_on"] = label; allv["evaluated_on"] = a.compression
    preds = [allv]
    for ev in a.eval_compression:
        Xe, me = load_split_crops(a.root, ev, a.cache, ["val", "test"], maxv)
        ve = video_table(me, predict(model, Xe, dev))
        r = compare_levels(pd.concat([vv, vt]), ve)
        print(f"\n== same {r['videos']} val+test videos: trained on {label} ==")
        print(f"evaluated at {a.compression}: AUC {r['auc_a']:.3f} ({r['lo_a']:.3f} to {r['hi_a']:.3f})")
        print(f"evaluated at {ev}: AUC {r['auc_b']:.3f} ({r['lo_b']:.3f} to {r['hi_b']:.3f})")
        ve["trained_on"], ve["evaluated_on"] = label, ev
        preds.append(ve)
    pd.concat(preds).to_csv(out / f"finetune_preds_{label}{tag}.csv", index=False)
    ck.unlink(missing_ok=True)                               # everything is saved: the checkpoint is no longer needed
    print(f"\nsaved predictions and weights under {out}")
    print("Read validation more than the small test split.")


if __name__ == "__main__":
    main()
