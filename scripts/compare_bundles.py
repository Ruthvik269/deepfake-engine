r"""Compare two engine bundles on the same videos, after `python scripts/retrain_all.py --arch efficientnet_b0` has run.
  python scripts/compare_bundles.py
Reads the engine validation logs (full FaceForensics++ test split at c23 and c40) and the external result files of both bundles,
and prints AUC, equal-error rate, class-balanced calibration error and the engine's own catch and false-alarm rates side by side.
Defaults: current = the Phase 2 ResNet-18 bundle (logs *_new, cache\external\*_full.csv); new = tag effb0."""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.external import group_of     # noqa: E402
from engine.metrics import evaluate      # noqa: E402

LINE = re.compile(r"engine AUC: ([0-9.]+); at its threshold: catches (\d+)% of fakes, flags (\d+)% of real videos")


def from_log(path):
    """(AUC, caught %, flagged %) from a validate_engine log, or None."""
    p = Path(path)
    if not p.exists():
        return None
    m = LINE.search(p.read_text(encoding="utf-8", errors="replace"))
    return (float(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def from_csv(path, n_boot=300):
    """Metrics of an evaluate_external result file, or None."""
    p = Path(path)
    if not p.exists():
        return None
    d = pd.read_csv(p)
    ok = d[d.status == "ok"]
    r = evaluate(ok.label.values, ok.score.astype(float).values, ok.path.map(group_of).values, n_boot=n_boot)
    likely = ok.verdict == "likely manipulated"
    r["caught"] = float(likely[ok.label == 1].mean() * 100)
    r["flagged"] = float(likely[ok.label == 0].mean() * 100)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-tag", default="new", help="suffix of the current bundle's validate logs (validate_c23_<tag>.log)")
    ap.add_argument("--old-ext", default="full", help="suffix of the current bundle's external files (dfd_<tag>.csv)")
    ap.add_argument("--new-tag", default="effb0")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--ext", default="cache/external")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    rows = []
    for lv in ("c23", "c40"):
        for who, tag in (("current", a.old_tag), ("new", a.new_tag)):
            r = from_log(Path(a.logs) / f"validate_{lv}_{tag}.log")
            rows.append({"test set": f"FaceForensics++ {lv} (700 videos)", "bundle": who,
                         **({"AUC": r[0], "caught %": r[1], "flagged %": r[2]} if r else {"AUC": np.nan})})
    for name, label in (("dfd", "DeepFakeDetection (180)"), ("celebdf", "Celeb-DF (518)")):
        for who, tag in (("current", a.old_ext), ("new", a.new_tag)):
            r = from_csv(Path(a.ext) / f"{name}_{tag}.csv", a.boot)
            rows.append({"test set": label, "bundle": who, **({"AUC": r["auc"], "EER": r["eer"], "ECE bal.": r["ece_balanced"],
                         "caught %": r["caught"], "flagged %": r["flagged"]} if r else {"AUC": np.nan})})
    T = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\nSame videos, full engine (calibration, quality routing, thresholds). 'caught' and 'flagged' are at the engine's own threshold.")
    print(T.round(3).to_string(index=False))
    missing = T[T.AUC.isna()]
    if len(missing):
        print("\nmissing results (that step has not run yet):", ", ".join(f"{r['test set']} / {r['bundle']}" for _, r in missing.iterrows()))
    Path("reports").mkdir(exist_ok=True)
    T.to_csv("reports/compare_bundles.csv", index=False)
    print("saved reports\\compare_bundles.csv")


if __name__ == "__main__":
    main()
