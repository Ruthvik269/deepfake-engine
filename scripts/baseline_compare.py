r"""Train a baseline network exactly like the project's ResNet-18 and compare both on the same crops.
  python scripts/baseline_compare.py --smoke
  python scripts/baseline_compare.py                      # EfficientNet-B0 at c23, about 3-5 hours on an RTX 3050 (run it overnight)
  python scripts/baseline_compare.py --seed 1             # another training run with a different seed (repeat runs show the noise)
  python scripts/baseline_compare.py --arch resnet18 --seed 1   # an extra ResNet-18 run (seed 0 is the project model, never retrained here)
  python scripts/baseline_compare.py --summary            # mean and range over all finished runs
Same training crops (the on-disk file in cache\memmap), same loss, optimiser, epochs and validation-based epoch choice. The baseline's
weights go to cache\baselines\ and never touch the demo's models. Training saves a checkpoint after every epoch: if it is interrupted,
run the same command again and it continues from the last finished epoch. The existing ResNet-18 weights (cache\ff\models\resnet18_<level>.pt)
are scored on the same FaceForensics++ validation and test crops and the same external crops. If the baseline's weights already exist,
training is skipped (use --retrain to force it). If the GPU runs out of memory, add --batch 16."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.training.baseline import compare, wide_table                                        # noqa: E402
from engine.training.ext_crops import load_external_crops                                        # noqa: E402
from engine.training.finetune import ARCHS, build_classifier, fine_tune, load_split_crops, predict  # noqa: E402


def run_name(arch: str, level: str, seed: int) -> str:
    """File stem of one training run. Seed 0 keeps the original names, so earlier results stay valid."""
    return f"{arch}_{level}" if seed == 0 else f"{arch}_{level}_s{seed}"


def summary_table(out: Path, level: str) -> pd.DataFrame:
    """Mean, minimum and maximum AUC per model and set over all finished runs (compare_*.csv). The project ResNet-18 appears in
    every file but is counted once, as 'resnet18 seed 0'."""
    rows = []
    for f in sorted(out.glob(f"compare_*_{level}*.csv")):
        R = pd.read_csv(f)
        R["model"] = R.model.replace({"resnet18 (project model)": "resnet18 seed 0"})
        rows.append(R)
    if not rows:
        raise SystemExit(f"no finished runs in {out}")
    R = pd.concat(rows).drop_duplicates(subset=["model", "set"])
    R["arch"] = R.model.str.replace(r" seed \d+$", "", regex=True)
    g = R.groupby(["arch", "set"], sort=False).auc
    t = pd.DataFrame({"runs": g.size(), "mean AUC": g.mean().round(3), "min": g.min().round(3), "max": g.max().round(3)})
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="efficientnet_b0", choices=list(ARCHS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summary", action="store_true", help="only print mean and range over the finished runs in --out")
    ap.add_argument("--root", default="data/FaceForensics")
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--cache", default="cache/ff")
    ap.add_argument("--memmap", default="cache/memmap")
    ap.add_argument("--ext-cache", default="cache/external_crops")
    ap.add_argument("--external", nargs="*", default=["dfd_img", "celebdf_img"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--out", default="cache/baselines")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if a.summary:
        print(summary_table(Path(a.out), a.compression).to_string())
        return
    if a.arch == "resnet18" and a.seed == 0:
        raise SystemExit("seed 0 of resnet18 is the project model (cache\\ff\\models\\resnet18_c23.pt); use --seed 1 or higher for extra runs")
    import torch
    maxv = 0
    if a.smoke:
        maxv, a.epochs, a.boot, a.out, a.memmap = 12, 1, 30, a.out + "_smoke", None
    lv = a.compression
    data = {f"FF++ {lv} val": load_split_crops(a.root, lv, a.cache, ["val"], maxv),
            f"FF++ {lv} test": load_split_crops(a.root, lv, a.cache, ["test"], maxv)}
    for name in a.external:
        try:
            data[name] = load_external_crops(a.ext_cache, name, 4, 10 if a.smoke else 0)
        except Exception as e:
            print(f"skipped external set {name}: {type(e).__name__}: {str(e)[:100]}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import os
    name = run_name(a.arch, lv, a.seed)
    weights, ck = out / f"{name}.pt", out / f"{name}.ckpt"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.retrain:
        weights.unlink(missing_ok=True)
        ck.unlink(missing_ok=True)
    if weights.exists():
        print(f"using existing baseline weights {weights} (add --retrain to train again)")
        base = build_classifier(a.arch, pretrained=False)
        try:
            base.load_state_dict(torch.load(weights, map_location=dev))
        except Exception as e:
            raise SystemExit(f"the saved weights {weights} could not be read ({type(e).__name__}); run again with --retrain")
        base.to(dev).eval()
    else:
        Xtr, mtr = load_split_crops(a.root, lv, a.cache, ["train"], maxv, memmap_dir=a.memmap)
        Xva, mva = data[f"FF++ {lv} val"]
        print(f"training {a.arch} on {len(Xtr)} crops ({mtr.uid.nunique()} videos), {a.epochs} epochs, batch {a.batch}")
        base, dev, _ = fine_tune(Xtr, mtr, Xva, mva, a.epochs, a.batch, a.lr, seed=a.seed, arch=a.arch, checkpoint=ck)
        torch.save(base.state_dict(), str(weights) + ".partial")
        os.replace(str(weights) + ".partial", weights)
        ck.unlink(missing_ok=True)
        print(f"saved {weights}")
    models = {f"{a.arch} seed {a.seed}": (base, dev)}
    ref = Path(a.cache) / "models" / f"resnet18_{lv}.pt"
    if ref.exists() and not a.smoke:
        r18 = build_classifier("resnet18", pretrained=False)
        r18.load_state_dict(torch.load(ref, map_location=dev))
        models = {"resnet18 (project model)": (r18.to(dev).eval(), dev), **models}
    else:
        print(f"note: {ref} not used ({'smoke run' if a.smoke else 'not found'}), so only the baseline is scored")
    R = compare(models, data, predict, a.boot)
    params = {n: sum(p.numel() for p in m.parameters()) / 1e6 for n, (m, _) in models.items()}
    R["params_million"] = R.model.map(params)
    R.to_csv(out / f"compare_{name}.csv", index=False)
    show = R.copy()
    show["AUC (95% CI)"] = [f"{x:.3f} ({lo:.3f}-{hi:.3f})" for x, lo, hi in zip(R.auc, R.ci_low, R.ci_high)]
    show["caught at 5/10/20% FA"] = [f"{x:.0%} / {y:.0%} / {z:.0%}" for x, y, z in zip(R.caught_at_5pct, R.caught_at_10pct, R.caught_at_20pct)]
    pd.set_option("display.width", 220)
    print("\nsame crops, raw model scores (no calibration, no routing):")
    print(show[["model", "set", "real", "fake", "AUC (95% CI)", "caught at 5/10/20% FA"]].to_string(index=False))
    print("\nAUC by model and set:")
    print(wide_table(R).round(3).to_string())
    print("\nparameters (millions):", {k: round(v, 1) for k, v in params.items()})
    print(f"saved {out / f'compare_{name}.csv'}. One training run per model: compare several seeds (--summary) before drawing conclusions.")


if __name__ == "__main__":
    main()
