"""Spatial cue: frozen ImageNet CNN embeddings of face crops (torchvision). Needs PyTorch.

Embeddings are computed per crop; training happens on crops (more samples than videos) and the
predictions are averaged per video."""
from __future__ import annotations

import numpy as np

from engine.base import Branch, BranchOutput, WindowData

BACKBONES = {"resnet18": 512, "efficientnet_b0": 1280}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sp_names(dim: int) -> list[str]:
    return [f"sp_{i:04d}" for i in range(dim)]


def load_backbone(name: str = "resnet18", device: str | None = None, pretrained: bool = True):
    """Return (model in eval mode, device, embedding size). pretrained=True downloads ImageNet weights."""
    import torch
    from torchvision import models

    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = torch.nn.Identity()
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier = torch.nn.Identity()
    else:
        raise ValueError(f"unknown backbone {name!r}; choose from {list(BACKBONES)}")
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return m.eval().to(dev), dev, BACKBONES[name]


def embed_crops(crops: np.ndarray, model, device: str, batch: int = 32) -> np.ndarray:
    """crops (K, H, W, 3) uint8 RGB -> (K, dim) float32 embeddings."""
    import torch

    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), batch):
            x = torch.from_numpy(np.ascontiguousarray(crops[i:i + batch])).to(device).permute(0, 3, 1, 2).float() / 255.0
            out.append(model((x - mean) / std).cpu().numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 0), np.float32)


class SpatialBranch(Branch):
    name = "spatial"

    def __init__(self, backbone: str = "resnet18", pretrained: bool = True):
        self.model, self.device, self.dim = load_backbone(backbone, pretrained=pretrained)

    def extract(self, w: WindowData) -> BranchOutput:
        if w.crops is None or len(w.crops) == 0:
            raise ValueError("SpatialBranch needs WindowData.crops")
        emb = embed_crops(w.crops, self.model, self.device).mean(axis=0)
        return BranchOutput(self.name, sp_names(self.dim), emb, confidence=float(w.valid_fraction))
