"""Do general-purpose image features separate real from fake faces better than our fine-tuned ResNet-18 on OTHER datasets?

Each backbone (ImageNet ResNet-50, ImageNet ViT-B/16, CLIP ViT-B/16, DINOv2 ViT-S/14) is used frozen: its embeddings of the face crops
are cached, a logistic regression is fitted on FaceForensics++ training crops (the strength chosen on FaceForensics++ validation only),
and the result is scored on FaceForensics++ validation and test and on every external set with the same video-level protocol as the rest
of the project. Nothing external is used to choose anything. The orchestration is separate from the torch code so it can be tested without a GPU."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .feature_analysis import group_bootstrap_auc
from .finetune import video_auc, video_table
from ..operating import tpr_at_fpr

BACKBONES = ("resnet50", "vit_b16", "clip_b16", "dinov2_s")
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def make_embedder(name: str, device: str | None = None):
    """Return embed(uint8 crops (B, 224, 224, 3)) -> float32 (B, d). Heavy imports happen here only."""
    import torch
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    mean, std = IMAGENET_MEAN, IMAGENET_STD
    if name in ("resnet50", "vit_b16"):
        import torchvision.models as tvm
        if name == "resnet50":
            m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
            m.fc = torch.nn.Identity()
        else:
            m = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
            m.heads = torch.nn.Identity()
        fwd = m
    elif name == "clip_b16":
        import open_clip                                           # pip install open_clip_torch
        m, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
        mean, std = open_clip.OPENAI_DATASET_MEAN, open_clip.OPENAI_DATASET_STD
        fwd = m.encode_image
    elif name == "dinov2_s":
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        fwd = m
    else:
        raise ValueError(f"unknown backbone '{name}'; choose from {BACKBONES}")
    m.eval().to(dev)
    mean_t = torch.tensor(mean, device=dev).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed(xb: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(np.ascontiguousarray(xb)).to(dev).permute(0, 3, 1, 2).float() / 255.0
        t = (t - mean_t) / std_t
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            z = fwd(t)
        return z.float().cpu().numpy()
    return embed


def embed_all(embed_fn, X: np.ndarray, batch: int = 64) -> np.ndarray:
    return np.concatenate([embed_fn(X[i:i + batch]) for i in range(0, len(X), batch)]).astype(np.float32)


def cached_embeddings(cache_dir, backbone: str, key: str, X: np.ndarray, embed_fn, batch: int = 64) -> np.ndarray:
    """Embeddings of X, saved under cache_dir/backbone/key.npy and reused when the number of crops still matches."""
    path = Path(cache_dir) / backbone / f"{key}.npy"
    if path.exists():
        E = np.load(path)
        if len(E) == len(X):
            return E
    E = embed_all(embed_fn, X, batch)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, E)
    return E


def fit_probe(Etr: np.ndarray, ytr: np.ndarray, Eva: np.ndarray, meta_va: pd.DataFrame, Cs=(0.001, 0.01, 0.1, 1.0)):
    """Logistic regression on standardised embeddings; C is chosen by FaceForensics++ validation video AUC. Returns (model, C, table of C -> val AUC)."""
    best, rows = None, []
    for C in Cs:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
        model.fit(Etr, ytr)
        auc = video_auc(video_table(meta_va, model.predict_proba(Eva)[:, 1]))
        rows.append({"C": C, "val_auc": auc})
        if best is None or auc > best[0]:
            best = (auc, C, model)
    return best[2], best[1], pd.DataFrame(rows)


def run_probe(backbone_names, embedder_factory, data: dict, train: str = "ff_train", val: str = "ff_val", n_boot: int = 200,
              fprs=(0.05, 0.10, 0.20), cache_dir=None, Cs=(0.001, 0.01, 0.1, 1.0), log=print) -> pd.DataFrame:
    """data: set name -> (crops, meta). The `train` set is fitted on, `val` picks C, every other set is only scored.
    A backbone that cannot be loaded (for example a package that is not installed) is skipped with a message."""
    rows = []
    for bb in backbone_names:
        try:
            embed = embedder_factory(bb)
        except Exception as e:
            log(f"skipped {bb}: {type(e).__name__}: {str(e)[:120]}")
            continue
        log(f"{bb}: embedding {sum(len(X) for X, _ in data.values())} crops ...")
        E = {k: (cached_embeddings(cache_dir, bb, k, X, embed) if cache_dir else embed_all(embed, X)) for k, (X, _) in data.items()}
        model, C, table = fit_probe(E[train], data[train][1].label.values, E[val], data[val][1], Cs)
        row = {"backbone": bb, "dim": int(E[train].shape[1]), "best_C": C}
        for name, (_, meta) in data.items():
            if name == train:
                continue
            vt = video_table(meta, model.predict_proba(E[name])[:, 1])
            auc, lo, hi = group_bootstrap_auc(vt.label.values, vt.p.values, vt.group.values, n_boot)
            tp = tpr_at_fpr(vt.label.values, vt.p.values, fprs)
            row.update({f"{name}_auc": auc, f"{name}_ci_low": lo, f"{name}_ci_high": hi})
            row.update({f"{name}_caught_at_{int(x * 100)}pct": tp[x] for x in fprs})
        rows.append(row)
        log("   " + ", ".join(f"{k.replace('_auc', '')} {row[k]:.3f}" for k in row if k.endswith("_auc")))
    return pd.DataFrame(rows)
