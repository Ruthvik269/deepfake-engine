import numpy as np
import pandas as pd

from engine.training.routing import routing_table


def preds(trained_on, evaluated_on, strength, n=200, seed=0, offset=0.0):
    rng = np.random.default_rng(seed + hash((trained_on, evaluated_on)) % 1000)
    label = (np.arange(n) % 4 != 0).astype(int)
    p = 1 / (1 + np.exp(-(strength * (label - 0.5) * 2 + offset + rng.normal(0, 1, n))))
    return pd.DataFrame({"uid": [f"u{i}" for i in range(n)], "label": label, "group": np.arange(n) // 4, "p": p,
                         "trained_on": trained_on, "evaluated_on": evaluated_on})


def test_routing_beats_single_model_on_mixed_quality():
    P = pd.concat([preds("c23", "c23", 2.5), preds("c23", "c40", 0.3, offset=1.5),      # c23 model: great at c23, weak and shifted at c40
                   preds("c40", "c40", 1.2), preds("c40", "c23", 1.0)])
    t = routing_table(P, ("c23", "c40"), n_boot=40).set_index("strategy")
    routed = t.loc["quality-routed: model matched to the video's level", "pooled_auc"]
    single = t.loc["one model, trained on c23", "pooled_auc"]
    assert routed > single + 0.05
    assert t.loc["one model, trained on c23", "auc_at_c23"] > t.loc["one model, trained on c23", "auc_at_c40"] + 0.2


def test_only_commonly_scored_videos_are_used():
    a = pd.concat([preds("c23", "c23", 2.0), preds("c23", "c40", 1.0)])
    b = pd.concat([preds("c40", "c40", 1.0, n=150), preds("c40", "c23", 1.0, n=150)])
    t = routing_table(pd.concat([a, b]), ("c23", "c40"), n_boot=30)
    assert t.videos_x_levels.max() <= 300
