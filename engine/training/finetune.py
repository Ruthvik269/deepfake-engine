"""Fine-tune a CNN on cached face crops (crop-level training, video-level evaluation). Needs PyTorch.
Pure-pandas helpers (loading, aggregation, level comparison) are separate from the torch training loop."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from engine.data import scan_videos

from .feature_analysis import group_bootstrap_auc


def _crop_items(root, compression, cache, splits, max_videos):
    df = scan_videos(root, compression)
    df = df[df.split.isin(list(splits))].sort_values("uid")
    if max_videos:                                           # small balanced subset, for smoke tests
        df = pd.concat([g.head(max_videos) for _, g in df.groupby("label")])
    items = []
    for r in df.itertuples():
        f = Path(cache) / "crops" / compression / f"{r.method}__{r.video_id}.npz"
        if f.exists():
            items.append((r, f))
    return items


def load_split_crops(root, compression: str, cache: str, splits, max_videos: int = 0, min_found: int = 4, memmap_dir=None, log=print):
    """Return (crops (N, H, W, 3) uint8, meta DataFrame with uid/label/group/method/split per crop).

    With memmap_dir, the crops are written once into a file there and returned as a read-only memory-mapped array, so a large training
    set (the full FaceForensics++ train split is about 6 GB of crops) does not have to fit in RAM; training reads one batch at a time.
    The file is reused while the cached crop files are unchanged. Without it, the crops are copied into one array video by video, so
    memory peaks at about one copy, not two."""
    items = _crop_items(root, compression, cache, splits, max_videos)
    if memmap_dir is not None:
        return _load_memmap(items, compression, splits, max_videos, min_found, memmap_dir, log)
    crops, meta = [], []
    for r, f in items:
        c = np.load(f, allow_pickle=True)["crops"]
        if len(c) < min_found:
            continue
        crops.append(c)
        meta += [(r.uid, r.label, r.group, r.method, r.split)] * len(c)
    if not crops:
        raise ValueError(f"no cached crops found for {compression} {list(splits)}; run extract_frame_features.py first")
    X = np.empty((sum(len(c) for c in crops),) + crops[0].shape[1:], np.uint8)
    pos = 0
    for i in range(len(crops)):                              # move, freeing each video's crops as soon as they are copied
        n = len(crops[i])
        X[pos:pos + n] = crops[i]
        pos += n
        crops[i] = None
    return X, pd.DataFrame(meta, columns=["uid", "label", "group", "method", "split"])


def _load_memmap(items, compression, splits, max_videos, min_found, memmap_dir, log=print):
    """Each version of the crop file is named after a fingerprint of the cached crop files and written under a temporary name first.
    So a file that may still be memory-mapped is never opened for writing again (Windows forbids that), a half-written file is never
    reused, and changed crops simply produce a new file. Old versions are deleted when the system allows it."""
    import hashlib
    import os
    d = Path(memmap_dir)
    d.mkdir(parents=True, exist_ok=True)
    key = f"{compression}_{'-'.join(sorted(splits))}_n{max_videos}_m{min_found}"
    tag = hashlib.sha1("|".join(f"{f.name}:{f.stat().st_size}:{f.stat().st_mtime_ns}" for _, f in items).encode()).hexdigest()[:16]
    xp, mp = d / f"crops_{key}_{tag}.npy", d / f"meta_{key}_{tag}.csv"
    dtypes = {"uid": str, "group": str, "method": str, "split": str}
    if xp.exists() and mp.exists():
        log(f"reusing the crop file {xp} (the cached crops have not changed)")
    else:
        import time
        t0, step = time.time(), max(1, len(items) // 10)
        log(f"writing the {compression} {'+'.join(splits)} crops of {len(items)} videos into {xp} (done once; reused later) ...")
        counts, shape = [], None
        for k, (_, f) in enumerate(items, 1):                # first pass: how many crops, without keeping them
            if k % step == 0:
                log(f"   counting: {k}/{len(items)} videos, {(time.time() - t0) / 60:.1f} min")
            with np.load(f, allow_pickle=True) as z:
                c = z["crops"]
                counts.append(len(c))
                if shape is None and len(c):
                    shape = c.shape[1:]
        keep = [(r, f, n) for (r, f), n in zip(items, counts) if n >= min_found]
        if not keep:
            raise ValueError(f"no cached crops found for {compression} {list(splits)}; run extract_frame_features.py first")
        total = sum(n for _, _, n in keep)
        tmp = d / (xp.name + ".partial")
        X = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(total,) + tuple(shape))
        pos, meta = 0, []
        for k, (r, f, n) in enumerate(keep, 1):              # second pass: write the crops into the file
            if k % step == 0:
                log(f"   writing: {k}/{len(keep)} videos ({pos * int(np.prod(shape)) / 1e9:.1f} GB), {(time.time() - t0) / 60:.1f} min")
            with np.load(f, allow_pickle=True) as z:
                X[pos:pos + n] = z["crops"]
            pos += n
            meta += [(r.uid, r.label, r.group, r.method, r.split)] * n
        X.flush()
        del X                                                # close the mapping before the rename
        os.replace(tmp, xp)
        mtmp = d / (mp.name + ".partial")
        pd.DataFrame(meta, columns=["uid", "label", "group", "method", "split"]).to_csv(mtmp, index=False)
        os.replace(mtmp, mp)
        log(f"crop file ready: {total} crops, {total * int(np.prod(shape)) / 1e9:.1f} GB, {(time.time() - t0) / 60:.1f} min")
        for old in list(d.glob(f"crops_{key}_*.npy")) + list(d.glob(f"meta_{key}_*.csv")):
            if old not in (xp, mp):
                try:
                    old.unlink()
                except OSError:                              # still mapped by an earlier array (Windows): leave it
                    pass
    return np.load(xp, mmap_mode="r"), pd.read_csv(mp, dtype=dtypes)


def video_table(meta: pd.DataFrame, prob: np.ndarray) -> pd.DataFrame:
    """Average the crop probabilities of each video."""
    t = meta.assign(p=np.asarray(prob))
    return t.groupby("uid", as_index=False).agg(label=("label", "first"), group=("group", "first"),
                                                method=("method", "first"), split=("split", "first"), p=("p", "mean"))


def video_auc(v: pd.DataFrame) -> float:
    return float(roc_auc_score(v.label, v.p)) if v.label.nunique() == 2 else float("nan")


def auc_by_method(v: pd.DataFrame) -> dict:
    real = v[v.label == 0]
    out = {}
    for m, g in v[v.label == 1].groupby("method"):
        out[m] = float(roc_auc_score(np.r_[real.label, g.label], np.r_[real.p, g.p]))
    return out


def compare_levels(va: pd.DataFrame, vb: pd.DataFrame, n_boot: int = 200) -> dict:
    """Same videos only: AUC of a model's video scores at two compression levels, with group-bootstrap intervals."""
    common = sorted(set(va.uid) & set(vb.uid))
    out = {"videos": len(common)}
    for name, v in (("a", va), ("b", vb)):
        v = v[v.uid.isin(common)]
        auc, lo, hi = group_bootstrap_auc(v.label.values, v.p.values, v.group.values, n_boot)
        out.update({f"auc_{name}": auc, f"lo_{name}": lo, f"hi_{name}": hi})
    return out


# ---------------------------------------------------------------- torch part
def training_batch(X: np.ndarray, idx, augment=None, rng=None) -> np.ndarray:
    """The uint8 crops of one training batch, optionally degraded by augment(batch, rng) -> batch."""
    xb = X[idx]
    return augment(xb, rng) if augment is not None else xb


def _prep(xb: np.ndarray, device, mean, std, train: bool):
    import torch
    x = torch.from_numpy(np.ascontiguousarray(xb)).to(device).permute(0, 3, 1, 2).float() / 255.0
    if train:                                                # horizontal flip only: keeps high-frequency traces intact
        flip = torch.rand(len(x), device=device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    return (x - mean) / std


def predict(model, X: np.ndarray, device: str, batch: int = 64) -> np.ndarray:
    import torch
    from engine.branches.spatial import MEAN, STD
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(torch.sigmoid(model(_prep(X[i:i + batch], device, mean, std, False)).squeeze(1)).cpu().numpy())
    return np.concatenate(out)


ARCHS = ("resnet18", "resnet50", "efficientnet_b0")


def build_classifier(arch: str = "resnet18", pretrained: bool = True):
    """An ImageNet network with a single-logit real/fake head. resnet18 is the project's model; the others are baselines."""
    import torch.nn as nn
    from torchvision import models
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(512, 1)
    elif arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(2048, 1)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(1280, 1)
    else:
        raise ValueError(f"unknown architecture '{arch}'; choose from {ARCHS}")
    return m


def fine_tune(Xtr, mtr, Xva, mva, epochs: int = 4, batch: int = 32, lr: float = 1e-4, device: str | None = None,
              pretrained: bool = True, seed: int = 0, augment=None, log=print, arch: str = "resnet18", checkpoint=None):
    """Fine-tune an ImageNet network (ResNet-18 unless `arch` says otherwise) as a real/fake classifier. Keeps the epoch with the
    best validation video-level AUC. Returns (model with best weights, device, history).

    checkpoint: a file path. The full training state is saved there after every epoch, and a later call with the same model, data
    size and settings continues after the last finished epoch (also when all epochs were done but the caller never saved the result).
    The caller should delete the file once it has saved the final weights."""
    import torch
    import torch.nn as nn
    from torchvision import models
    from engine.branches.spatial import MEAN, STD

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    arng = np.random.default_rng(seed + 10007)            # separate stream for augmentation, so batches keep the same order with or without it
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev == "cpu":
        log("WARNING: training on CPU will be slow; install the CUDA build of PyTorch to use your GPU")
    model = build_classifier(arch, pretrained)
    model.to(dev)
    y = mtr.label.values.astype(np.float32)
    pos_weight = torch.tensor(float((y == 0).sum()) / max(float((y == 1).sum()), 1.0), device=dev)   # fakes are the majority
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    best, best_state, history = -1.0, None, []
    import os
    import time
    start_ep = 1
    ck_key = {"arch": arch, "n_train": int(len(Xtr)), "batch": int(batch), "lr": float(lr), "seed": int(seed)}
    if checkpoint is not None and Path(checkpoint).exists():
        try:
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)   # RNG states must stay on the CPU; weights move to the GPU when loaded
        except Exception as e:
            ck = None
            log(f"could not read the checkpoint {checkpoint} ({type(e).__name__}); starting from the beginning")
        if ck is not None and ck.get("key") == ck_key:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            best, best_state, history = ck["best"], ck["best_state"], ck["history"]
            rng.bit_generator.state, arng.bit_generator.state = ck["rng"], ck["arng"]
            torch.set_rng_state(ck["torch_rng"])
            if dev == "cuda" and ck.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all(ck["cuda_rng"])
            start_ep = ck["epoch"] + 1
            log(f"resuming from the checkpoint: {ck['epoch']} of {epochs} epochs already done (best validation AUC so far {best:.3f})")
        elif ck is not None:
            log("the checkpoint belongs to a different run (another model, data size or settings); starting from the beginning")
    nb = (len(Xtr) + batch - 1) // batch
    every = max(1, nb // 10)
    log(f"training on {len(Xtr)} crops: {nb} batches per epoch, {epochs} epochs")
    for ep in range(start_ep, epochs + 1):
        model.train()
        perm, total = rng.permutation(len(Xtr)), 0.0
        t0 = time.time()
        for bi, i in enumerate(range(0, len(perm), batch), 1):
            idx = perm[i:i + batch]
            xb = _prep(training_batch(Xtr, idx, augment, arng), dev, mean, std, True)
            yb = torch.from_numpy(y[idx]).to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb).squeeze(1), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            if bi % every == 0 and bi < nb:
                el = (time.time() - t0) / 60
                log(f"   epoch {ep}: {bi}/{nb} batches ({100 * bi // nb}%), {el:.1f} min so far, about {el * (nb - bi) / bi:.1f} min left in this epoch")
        log(f"   epoch {ep}: training pass done in {(time.time() - t0) / 60:.1f} min; checking on the validation crops ...")
        v = video_table(mva, predict(model, Xva, dev))
        auc = video_auc(v)
        history.append({"epoch": ep, "train_loss": total / len(Xtr), "val_video_auc": auc})
        log(f"epoch {ep}/{epochs}: train loss {total / len(Xtr):.4f} | val video AUC {auc:.3f}")
        if auc > best:
            best, best_state = auc, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if checkpoint is not None:                          # written to a temporary file first, so a crash cannot leave a broken checkpoint
            tmp = Path(str(checkpoint) + ".partial")
            torch.save({"key": ck_key, "epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(), "best": best, "best_state": best_state,
                        "history": history, "rng": rng.bit_generator.state, "arng": arng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if dev == "cuda" else None}, tmp)
            os.replace(tmp, checkpoint)
            log(f"   checkpoint saved after epoch {ep} (stopping now loses nothing; run the same command to continue)")
    model.load_state_dict(best_state)
    return model, dev, history
