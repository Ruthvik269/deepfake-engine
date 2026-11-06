"""Does more training data help? Train on nested subsets of the training PEOPLE (pairs), evaluate every model on the same
validation and test videos. The orchestration is separate from the torch training so it can be tested without a GPU."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .feature_analysis import group_bootstrap_auc
from .finetune import video_auc, video_table
from ..operating import tpr_at_fpr


def nested_group_subsets(groups, fractions, seed: int = 0) -> dict:
    """fraction -> set of groups; smaller fractions are always contained in larger ones (same seed)."""
    ug = np.array(sorted(set(groups)))
    order = np.random.default_rng(seed).permutation(ug)
    return {f: set(order[: max(1, int(np.ceil(f * len(ug))))].tolist()) for f in fractions}


def run_learning_curve(Xtr, mtr, Xva, mva, Xte, mte, fractions, train_fn, predict_fn, seed: int = 0, n_boot: int = 200,
                       fprs=(0.05, 0.10, 0.20), log=print, on_row=None) -> pd.DataFrame:
    """train_fn(X, meta, Xval, meta_val) -> (model, device); predict_fn(model, X, device) -> probabilities per crop."""
    subs = nested_group_subsets(mtr.group.values, fractions, seed)
    rows = []
    for f in fractions:
        mask = mtr.group.isin(subs[f]).values
        Xs, ms = (Xtr, mtr) if mask.all() else (Xtr[mask], mtr[mask].reset_index(drop=True))
        log(f"fraction {f:.2f}: {ms.uid.nunique()} training videos, {len(ms)} crops")
        model, dev = train_fn(Xs, ms, Xva, mva)
        vv = video_table(mva, predict_fn(model, Xva, dev))
        vt = video_table(mte, predict_fn(model, Xte, dev))
        auc, lo, hi = group_bootstrap_auc(vt.label.values, vt.p.values, vt.group.values, n_boot)
        tp = tpr_at_fpr(vt.label.values, vt.p.values, fprs)
        u = ms.drop_duplicates("uid")
        rows.append({"fraction": f, "train_videos": int(len(u)), "train_real": int((u.label == 0).sum()), "train_fake": int((u.label == 1).sum()),
                     "train_crops": int(len(ms)), "val_auc": video_auc(vv), "test_auc": auc, "test_ci": f"{lo:.3f} to {hi:.3f}",
                     **{f"caught_at_{int(x * 100)}pct_false_alarms": tp[x] for x in fprs}})
        if on_row:
            on_row(pd.DataFrame(rows))                                   # lets the caller save partial results
    return pd.DataFrame(rows)
