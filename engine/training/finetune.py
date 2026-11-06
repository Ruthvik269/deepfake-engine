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


def load_split_crops(root, compression: str, cache: str, splits, max_videos: int = 0, min_found: int = 4):
    """Return (crops (N, H, W, 3) uint8, meta DataFrame with uid/label/group/method/split per crop)."""
    df = scan_videos(root, compression)
    df = df[df.split.isin(list(splits))].sort_values("uid")
    if max_videos:                                           # small balanced subset, for smoke tests
        df = pd.concat([g.head(max_videos) for _, g in df.groupby("label")])
    crops, meta = [], []
    for r in df.itertuples():
        f = Path(cache) / "crops" / compression / f"{r.method}__{r.video_id}.npz"
        if not f.exists():
            continue
        c = np.load(f, allow_pickle=True)["crops"]
        if len(c) < min_found:
            continue
        crops.append(c)
        meta += [(r.uid, r.label, r.group, r.method, r.split)] * len(c)
    if not crops:
        raise ValueError(f"no cached crops found for {compression} {list(splits)}; run extract_frame_features.py first")
    return np.concatenate(crops), pd.DataFrame(meta, columns=["uid", "label", "group", "method", "split"])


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


def fine_tune(Xtr, mtr, Xva, mva, epochs: int = 4, batch: int = 32, lr: float = 1e-4, device: str | None = None,
              pretrained: bool = True, seed: int = 0, augment=None, log=print):
    """Fine-tune ResNet-18 (ImageNet weights) as a real/fake classifier. Keeps the epoch with the best
    validation video-level AUC. Returns (model with best weights, device, history)."""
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
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(512, 1)
    model.to(dev)
    y = mtr.label.values.astype(np.float32)
    pos_weight = torch.tensor(float((y == 0).sum()) / max(float((y == 1).sum()), 1.0), device=dev)   # fakes are the majority
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    best, best_state, history = -1.0, None, []
    for ep in range(1, epochs + 1):
        model.train()
        perm, total = rng.permutation(len(Xtr)), 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb = _prep(training_batch(Xtr, idx, augment, arng), dev, mean, std, True)
            yb = torch.from_numpy(y[idx]).to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb).squeeze(1), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        v = video_table(mva, predict(model, Xva, dev))
        auc = video_auc(v)
        history.append({"epoch": ep, "train_loss": total / len(Xtr), "val_video_auc": auc})
        log(f"epoch {ep}/{epochs}: train loss {total / len(Xtr):.4f} | val video AUC {auc:.3f}")
        if auc > best:
            best, best_state = auc, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, dev, history
