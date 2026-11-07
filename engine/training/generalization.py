"""Does more training data, or degraded training crops, help on other datasets?

Trains the c23 model for every combination of seed, training fraction and variant (plain or degraded crops), then scores each model on the
FaceForensics++ test videos and on cached crops of external test sets. The orchestration is separate from the torch training so it can be
tested without a GPU. External scores here are the raw c23-model score per video (no quality routing, no calibration), so they are comparable
across runs but not identical to the engine's pooled calibrated AUC."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .feature_analysis import group_bootstrap_auc
from .finetune import video_auc, video_table
from .learning_curve import nested_group_subsets
from ..operating import tpr_at_fpr


def run_generalization(Xtr, mtr, Xva, mva, Xte, mte, externals: dict, variants: dict, fractions, seeds, train_fn, predict_fn,
                       n_boot: int = 200, fprs=(0.05, 0.10, 0.20), log=print, on_row=None) -> pd.DataFrame:
    """externals: name -> (crops, meta). variants: name -> augment function or None.
    train_fn(X, meta, Xval, meta_val, augment, seed) -> (model, device); predict_fn(model, X, device) -> probability per crop."""
    rows, k, total = [], 0, len(seeds) * len(fractions) * len(variants)
    for seed in seeds:
        subs = nested_group_subsets(mtr.group.values, fractions, seed)
        for f in fractions:
            mask = mtr.group.isin(subs[f]).values
            Xs, ms = (Xtr, mtr) if mask.all() else (Xtr[mask], mtr[mask].reset_index(drop=True))
            for vname, aug in variants.items():
                k += 1
                t0 = time.time()
                log(f"[{k}/{total}] variant={vname} fraction={f:.2f} seed={seed}: {ms.uid.nunique()} training videos")
                model, dev = train_fn(Xs, ms, Xva, mva, aug, seed)
                vv = video_table(mva, predict_fn(model, Xva, dev))
                vt = video_table(mte, predict_fn(model, Xte, dev))
                row = {"variant": vname, "fraction": f, "seed": seed, "train_videos": int(ms.uid.nunique()),
                       "val_auc": video_auc(vv), "ff_test_auc": video_auc(vt)}
                for name, (Xe, me) in externals.items():
                    ve = video_table(me, predict_fn(model, Xe, dev))
                    auc, lo, hi = group_bootstrap_auc(ve.label.values, ve.p.values, ve.group.values, n_boot)
                    tp = tpr_at_fpr(ve.label.values, ve.p.values, fprs)
                    row.update({f"{name}_auc": auc, f"{name}_ci_low": lo, f"{name}_ci_high": hi})
                    row.update({f"{name}_caught_at_{int(x * 100)}pct": tp[x] for x in fprs})
                row["minutes"] = (time.time() - t0) / 60
                rows.append(row)
                log("   " + ", ".join(f"{c.replace('_auc', '')} AUC {row[c]:.3f}" for c in row if c.endswith("_auc")) + f"  ({row['minutes']:.1f} min)")
                if on_row:
                    on_row(pd.DataFrame(rows))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One line per variant and fraction: AUC mean and range over seeds, for FaceForensics++ test and every external set."""
    cols = [c for c in df.columns if c.endswith("_auc")]
    agg = {"seed": ("seed", "nunique"), "train_videos": ("train_videos", "first")}
    for c in cols:
        agg.update({f"{c}|mean": (c, "mean"), f"{c}|min": (c, "min"), f"{c}|max": (c, "max")})
    out = df.groupby(["variant", "fraction"], sort=False).agg(**agg).reset_index().rename(columns={"seed": "seeds"})
    return out


def score_sets(model, dev, data: dict, predict_fn, n_boot: int = 200, fprs=(0.05, 0.10, 0.20)) -> pd.DataFrame:
    """Score one trained model on several sets (name -> (crops, meta)): video-level AUC with a person-group bootstrap interval and the share of
    fakes caught at fixed false-alarm rates. Nothing here is used to choose anything."""
    rows = []
    for name, (X, meta) in data.items():
        vt = video_table(meta, predict_fn(model, X, dev))
        auc, lo, hi = group_bootstrap_auc(vt.label.values, vt.p.values, vt.group.values, n_boot)
        tp = tpr_at_fpr(vt.label.values, vt.p.values, fprs)
        rows.append({"set": name, "real": int((vt.label == 0).sum()), "fake": int((vt.label == 1).sum()), "auc": auc, "ci_low": lo, "ci_high": hi,
                     **{f"caught_at_{int(x * 100)}pct": tp[x] for x in fprs}})
    return pd.DataFrame(rows)
