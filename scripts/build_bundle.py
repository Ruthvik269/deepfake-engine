"""Package the trained models for the engine and the web demo.
Needs (from earlier steps): cache/ff/frame_features_c23.csv and _c40.csv, cache/ff/finetune_preds_c23.csv and _c40.csv,
cache/ff/models/resnet18_c23.pt and _c40.pt (written by scripts/finetune_spatial.py runs at each level).
python scripts/build_bundle.py
Another network (weights from scripts/baseline_compare.py):
python scripts/build_bundle.py --arch efficientnet_b0 --weights-dir cache/baselines --out models/bundle_v3
It then writes that network's validation and test predictions once (<weights-dir>/<arch>_preds/finetune_preds_<level>.csv) and
calibrates on them exactly as for ResNet-18. It refuses to overwrite models/bundle (the demo's bundle)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.bundle_builder import LEVELS, build_bundle   # noqa: E402


def write_preds(arch, weights, root, cache, level, out_csv, maxv=0):
    """Validation and test predictions of one network at one level, in the finetune_preds format."""
    import torch
    import pandas as pd
    from engine.training.finetune import build_classifier, load_split_crops, predict, video_table
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = build_classifier(arch, pretrained=False)
    m.load_state_dict(torch.load(weights, map_location=dev))
    m.to(dev).eval()
    parts = []
    for split in ("val", "test"):
        X, meta = load_split_crops(root, level, cache, [split], maxv)
        parts.append(video_table(meta, predict(m, X, dev)))
    P = pd.concat(parts)
    P["trained_on"], P["evaluated_on"] = level, level
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    P.to_csv(out_csv, index=False)
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/ff")
    ap.add_argument("--out", default="models/bundle")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--weights-dir", default=None, help="folder with <arch>_<level>.pt (for a network other than resnet18)")
    ap.add_argument("--root", default="data/FaceForensics")
    a = ap.parse_args()
    preds_dir, weights = None, None
    if a.arch != "resnet18":
        if not a.weights_dir:
            raise SystemExit("give --weights-dir for a network other than resnet18")
        if Path(a.out).resolve() == Path("models/bundle").resolve():
            raise SystemExit("refusing to overwrite the demo's bundle (models/bundle); choose another --out, for example models/bundle_v3")
        wd = Path(a.weights_dir)
        weights = {lv: wd / f"{a.arch}_{lv}.pt" for lv in LEVELS}
        missing = [str(p) for p in weights.values() if not p.exists()]
        if missing:
            raise SystemExit("missing weights: " + ", ".join(missing) + " (train them with scripts/baseline_compare.py --compression <level>)")
        preds_dir = wd / f"{a.arch}_preds"
        for lv in LEVELS:
            f = preds_dir / f"finetune_preds_{lv}.csv"
            if f.exists() and f.stat().st_mtime >= weights[lv].stat().st_mtime:
                print(f"reusing {f}")
            else:
                print(f"writing {a.arch} predictions at {lv} ...")
                write_preds(a.arch, weights[lv], a.root, a.cache, lv, f)
    meta = build_bundle(a.cache, a.out, arch=a.arch, preds_dir=preds_dir, weights=weights)
    print(f"bundle written to {a.out} (network: {a.arch})")
    fam = meta["familiarity"]
    print(f"  familiarity check: {fam['flagged_share_heldout']:.1%} of held-out FaceForensics++ videos would be flagged as unusual "
          f"(this should be small); limits {{{', '.join(f'{k}: {v:.1f}' for k, v in fam['limits'].items())}}}")
    for lv, r in meta["reference"].items():
        print(f"  {lv}: AUC val {r['auc_val']:.3f}, test {r['auc_test']:.3f}; at the chosen threshold, test balanced accuracy "
              f"{r['balanced_accuracy_test']:.2f} (TPR {r['true_positive_rate_test']:.2f}, FPR {r['false_positive_rate_test']:.2f}; "
              f"{r['n_real_test']} real / {r['n_fake_test']} fake test videos)")


if __name__ == "__main__":
    main()
