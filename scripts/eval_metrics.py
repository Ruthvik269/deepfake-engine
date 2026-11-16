r"""Equal-error rate (EER) and calibration error for the current models, from predictions that already exist (no retraining).
  python scripts/eval_metrics.py
Uses cache\ff\finetune_preds_{c23,c40}.csv (test split, calibrated with the bundle's own Platt parameters) and the engine's scores in
cache\external\dfd_full.csv and celebdf_full.csv. Writes reports\metrics.csv, reports\reliability_bins.csv and reports\reliability.svg
(open the SVG in a browser). See engine/metrics.py for why the class-balanced calibration error is the main number."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.bundle import Bundle, logit                              # noqa: E402
from engine.external import group_of                                  # noqa: E402
from engine.metrics import evaluate, reliability_svg                  # noqa: E402


def ff_set(cache, bundle, level):
    f = Path(cache) / f"finetune_preds_{level}.csv"
    if not f.exists():
        return None, f"{f} not found"
    P = pd.read_csv(f)
    P = P[(P.trained_on == level) & (P.evaluated_on == level) & (P.split == "test")]
    c = bundle.d["calibrators"][level]
    s = 1 / (1 + np.exp(-(c["a"] * logit(P.p.values) + c["b"])))
    return (P.label.values, s, P.group.astype(str).values), None


def ext_set(path):
    if not Path(path).exists():
        return None, f"{path} not found"
    d = pd.read_csv(path)
    d = d[d.status == "ok"]
    return (d.label.values, d.score.astype(float).values, d.path.map(group_of).values), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/ff")
    ap.add_argument("--bundle", default="models/bundle")
    ap.add_argument("--ext", action="append", default=None, help="name=csv (default: the full-data DeepFakeDetection and Celeb-DF results)")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    ext = a.ext or ["DeepFakeDetection=cache/external/dfd_full.csv", "Celeb-DF=cache/external/celebdf_full.csv"]
    bundle = Bundle.load(a.bundle)
    sets = {}
    for lv in ("c23", "c40"):
        data, err = ff_set(a.cache, bundle, lv)
        if err:
            print("skipped:", err)
        else:
            sets[f"FaceForensics++ {lv} test"] = data
    for item in ext:
        name, path = item.split("=", 1)
        data, err = ext_set(path)
        if err:
            print("skipped:", err)
        else:
            sets[name] = data
    rows, bins, curves = [], [], {}
    for name, (y, s, g) in sets.items():
        r = evaluate(y, s, g, a.bins, a.boot)
        rows.append({"set": name, **{k: v for k, v in r.items() if k != "table"}})
        bins += [{"set": name, **t} for t in r["table"]]
        curves[name] = r["table"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame(rows)
    R.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(bins).to_csv(out / "reliability_bins.csv", index=False)
    (out / "reliability.svg").write_text(reliability_svg(curves), encoding="utf-8")
    print("\nEqual-error rate and calibration (video level; 95% intervals resample people)")
    print(f"{'set':30s} {'real':>5s} {'fake':>5s} {'AUC':>6s}   {'EER (95% CI)':22s} {'ECE balanced (95% CI)':24s} {'Brier bal.':>10s} {'ECE plain':>10s}")
    for r in rows:
        print(f"{r['set']:30s} {r['real']:5d} {r['fake']:5d} {r['auc']:6.3f}   "
              f"{r['eer']:.3f} ({r['eer_ci'][0]:.3f}-{r['eer_ci'][1]:.3f})    "
              f"{r['ece_balanced']:.3f} ({r['ece_balanced_ci'][0]:.3f}-{r['ece_balanced_ci'][1]:.3f})       {r['brier_balanced']:10.3f} {r['ece_plain']:10.3f}")
    print(f"\nEER: false alarms = misses at that threshold (lower is better). ECE balanced: average gap between the score and the true share of "
          f"fakes, with real and fake weighted equally, which is what the calibration promises (0 is perfect). The plain ECE also reflects each "
          f"set's real:fake mix. Files: {out / 'metrics.csv'}, {out / 'reliability_bins.csv'}, {out / 'reliability.svg'}")


if __name__ == "__main__":
    main()
