r"""Adapt the decision threshold to a new domain, and measure how much that helps.

  python scripts/recalibrate_threshold.py simulate --name dfd
  python scripts/recalibrate_threshold.py apply --name dfd --target-fpr 0.10 --note "DeepFakeDetection"
  python scripts/recalibrate_threshold.py clear

`simulate` is an honest estimate: thresholds are chosen on some people and tested on different people. `apply` uses ALL the
labelled videos in the result file, so its own numbers are in-sample and optimistic; the engine labels the override clearly.
Needs cache/external/<name>.csv from scripts/evaluate_external.py."""
import argparse

import pandas as pd

from engine.external import group_of
from engine.recalibrate import apply_override, clear_override, rates, simulate, threshold_for_fpr
from engine.bundle_builder import youden_threshold


def load(name, level):
    R = pd.read_csv(f"cache/external/{name}.csv")
    R = R[R.status == "ok"].copy()
    R["group"] = R.path.map(group_of)
    level = level or R.detected_level.value_counts().index[0]
    R = R[R.detected_level == level]
    return R, level


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("simulate", "apply"):
        p = sub.add_parser(name)
        p.add_argument("--name", required=True)
        p.add_argument("--level", default=None, help="detected quality level to use (default: the most common one)")
        p.add_argument("--target-fpr", type=float, default=0.10)
        if name == "simulate":
            p.add_argument("--n", type=int, nargs="+", default=[5, 10, 20], help="calibration videos per class")
            p.add_argument("--repeats", type=int, default=300)
        else:
            p.add_argument("--youden", action="store_true", help="use Youden's J instead of a target false-alarm rate")
            p.add_argument("--note", default="domain-specific threshold")
            p.add_argument("--bundle", default="models/bundle")
    c = sub.add_parser("clear")
    c.add_argument("--bundle", default="models/bundle")
    a = ap.parse_args()

    if a.cmd == "clear":
        print("override removed" if clear_override(a.bundle) else "no override was set")
        return
    R, level = load(a.name, a.level)
    print(f"{a.name}: {len(R)} scored videos at level {level} ({int((R.label == 0).sum())} real, {int((R.label == 1).sum())} fake, "
          f"{R.group.nunique()} people)")
    if a.cmd == "simulate":
        _, S = simulate(R, a.n, a.target_fpr, a.repeats)
        S = S.copy()
        for k in ("tpr", "fpr"):
            S[k] = S[f"{k}_mean"].map("{:.0%}".format) + " (sd " + (S[f"{k}_sd"].fillna(0) * 100).map("{:.0f}".format) + ")"
        print("\nthresholds chosen on some people, tested on different people (mean over random splits):")
        print(S[["n", "method", "repeats", "tpr", "fpr"]].rename(columns={"n": "calibration videos per class", "tpr": "fakes caught", "fpr": "real flagged"}).to_string(index=False))
        print("\nn = 0 is the default threshold. With few calibration videos the result varies a lot (see the sd).")
        return
    t = youden_threshold(R.label.values, R.score.values) if a.youden else threshold_for_fpr(R[R.label == 0].score.values, a.target_fpr)
    tpr, fpr = rates(R.label, R.score >= t)
    d_tpr, d_fpr = rates(R.label, R.verdict == "likely manipulated")
    apply_override(a.bundle, level, t, a.note)
    print(f"\nthreshold for {level}-like video set to {t:.3f} ({'Youden' if a.youden else f'target {a.target_fpr:.0%} false alarms'}).")
    print(f"on these same videos (in-sample, optimistic): catches {tpr:.0%} of fakes, flags {fpr:.0%} of real; default was {d_tpr:.0%} / {d_fpr:.0%}.")
    print("The engine now reports an active override and that its reference performance no longer applies. Undo with: clear")


if __name__ == "__main__":
    main()
