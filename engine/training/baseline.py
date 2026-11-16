"""Compare a baseline network with the project's ResNet-18 on exactly the same crops."""
from __future__ import annotations

import pandas as pd

from .generalization import score_sets


def compare(models: dict, data: dict, predict_fn, n_boot: int = 200) -> pd.DataFrame:
    """models: name -> (model, device). data: set name -> (crops, meta). One row per model and set: video AUC with a person-group
    interval and the share of fakes caught at 5 / 10 / 20% false alarms. The same crops are scored by every model."""
    frames = []
    for name, (model, dev) in models.items():
        r = score_sets(model, dev, data, predict_fn, n_boot)
        r.insert(0, "model", name)
        frames.append(r)
    return pd.concat(frames, ignore_index=True)


def wide_table(R: pd.DataFrame) -> pd.DataFrame:
    """One row per model, one AUC column per set, e.g. for printing."""
    t = R.pivot(index="model", columns="set", values="auc")
    return t[[c for c in R.set.drop_duplicates()]].loc[list(R.model.drop_duplicates())]
