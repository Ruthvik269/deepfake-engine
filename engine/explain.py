"""Heatmaps for the demo: which image regions pushed the CNN's 'fake' score up (Grad-CAM; Selvaraju et al., ICCV 2017).
A heatmap shows where the model's evidence came from. It is NOT a map of where a face was edited, and it can point at hair, edges or
background. When the score is low, the evidence is weak everywhere and the map means little."""
from __future__ import annotations

import base64

import cv2
import numpy as np

NOTE = ("Heatmaps (Grad-CAM) of the face crops with the highest scores. Red marks the regions that pushed the model's score towards "
        "'fake' the most, and the colour is stronger the higher that crop's score. This shows where the model's evidence came from, not "
        "where the face was edited: the model tends to look at the mouth and nose in real and fake videos alike. Hover over a picture to see the plain crop.")
LOW_NOTE = ("No heatmap: the score is low, so there is little evidence of manipulation to map. (A map would still highlight some region, "
            "because each map is scaled to its own strongest point, and that could be misread as a fake area.)")


def cam_layer(model):
    """The last convolutional block: layer4[-1] for a ResNet, features[-1] for an EfficientNet (both 7x7 for a 224 crop)."""
    if hasattr(model, "layer4"):
        return model.layer4[-1]
    if hasattr(model, "features"):
        return model.features[-1]
    raise ValueError(f"no Grad-CAM layer known for {type(model).__name__}")


def gradcam(model, crops: np.ndarray, device: str) -> np.ndarray:
    """Grad-CAM maps (N, H, W) in [0, 1] for a one-logit network, taken at its last convolutional block (cam_layer)."""
    import torch
    from engine.branches.spatial import MEAN, STD
    from engine.training.finetune import _prep
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    store = {}
    hook = cam_layer(model).register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    try:
        model.eval()
        with torch.enable_grad():
            x = _prep(crops, device, mean, std, False)
            logits = model(x).reshape(len(crops))
            a = store["a"]
            g = torch.autograd.grad(logits.sum(), a)[0]                 # each crop's logit depends only on its own activations
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * a).sum(1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=tuple(crops.shape[1:3]), mode="bilinear", align_corners=False)[:, 0]
        cam = cam.detach().float().cpu().numpy()
    finally:
        hook.remove()
    peak = cam.reshape(len(cam), -1).max(1).reshape(-1, 1, 1)
    return np.clip(cam / (peak + 1e-8), 0.0, 1.0)


def top_frames(probs, k: int = 3) -> list[int]:
    """Indices of the k highest-scoring crops, highest first."""
    return [int(i) for i in np.argsort(-np.asarray(probs, float), kind="stable")[:k]]


def overlay(crop_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """Colour only where the map is warm: the blend weight grows with the map, so regions that did not matter keep their natural look."""
    c = np.clip(cam, 0, 1).astype(np.float32)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(c * 255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB).astype(np.float32)
    a = (alpha * c)[..., None]
    return np.uint8(np.clip((1 - a) * crop_rgb.astype(np.float32) + a * heat, 0, 255))


def data_uri(img_rgb: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(img_rgb), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode image")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def strength(score: float) -> float:
    """Blend weight for a crop's heatmap: weak evidence looks weak. A map is scaled to its own peak, so without this a crop scoring 0.01
    would look as alarming as one scoring 1.00."""
    return 0.6 * float(np.clip(score, 0.15, 1.0))


def build_explanation(crops: np.ndarray, scores, idxs, cams) -> dict:
    """The part of the result the page shows: one overlay and one plain crop per chosen frame, with its calibrated score."""
    return {"method": "Grad-CAM", "layer": "layer4", "note": NOTE, "skipped": False,
            "images": [{"frame": int(i), "score": float(scores[i]), "overlay": data_uri(overlay(crops[i], cam, strength(scores[i]))),
                        "crop": data_uri(crops[i])} for i, cam in zip(idxs, cams)]}


def skipped_explanation() -> dict:
    """What the page gets for a low-score result: a reason instead of pictures."""
    return {"method": "Grad-CAM", "layer": "layer4", "note": LOW_NOTE, "skipped": True, "images": []}
