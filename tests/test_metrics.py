import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from engine.metrics import calibration, eer, evaluate, group_bootstrap, reliability_svg


def test_eer_extremes_and_brute_force():
    assert eer([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])[0] == 0.0
    assert eer([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])[0] == 1.0
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(300), np.ones(300)]
    s = np.r_[rng.normal(0, 1, 300), rng.normal(1.2, 1, 300)]
    best = min(((abs((s[y == 0] >= t).mean() - (s[y == 1] < t).mean()), ((s[y == 0] >= t).mean() + (s[y == 1] < t).mean()) / 2)
                for t in np.unique(s)), key=lambda z: z[0])[1]
    rate, thr = eer(y, s)
    assert abs(rate - best) < 0.01 and abs((s[y == 0] >= thr).mean() - rate) < 0.02


def test_balanced_calibration_ignores_the_real_fake_mix():
    y, s = [0, 1, 1, 1, 1], [0.5] * 5                      # one real, four fakes, all scored 0.5: right if both classes were equally common
    assert calibration(y, s, balanced=True)["ece"] < 1e-9
    assert abs(calibration(y, s, balanced=False)["ece"] - 0.3) < 1e-9
    over = calibration([0, 1] * 50, [0.9] * 100)            # overconfident: says 0.9, true share 0.5
    assert abs(over["ece"] - 0.4) < 1e-9 and abs(over["brier"] - 0.41) < 1e-9
    good = calibration([1, 0, 0, 0, 1, 1, 1, 0], [0.25] * 4 + [0.75] * 4)
    assert good["ece"] < 1e-9 and [r["share_fake"] for r in good["table"]] == [0.25, 0.75]


def test_bootstrap_and_evaluate():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(60), np.ones(60)]
    s = np.clip(np.r_[rng.beta(2, 5, 60), rng.beta(5, 2, 60)], 0, 1)
    g = np.r_[np.arange(60) // 3, np.arange(60) // 3 + 100]
    lo, hi = group_bootstrap(y, s, g, lambda a, b: eer(a, b)[0], 100)
    r = evaluate(y, s, g, n_boot=100)
    assert lo <= r["eer"] <= hi and r["real"] == 60 and r["fake"] == 60 and 0.5 < r["auc"] <= 1
    assert r["ece_balanced_ci"][0] <= r["ece_balanced"] <= r["ece_balanced_ci"][1] + 1e-9 and r["table"]


def test_reliability_svg_is_valid_and_has_one_curve_per_set():
    t = calibration([0, 1] * 20, np.linspace(0.05, 0.95, 40))["table"]
    svg = reliability_svg({"A": t, "B": t})
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg") and svg.count("<polyline") == 2 and "A</text>" in svg and "B</text>" in svg


def test_script_end_to_end(tmp_path):
    cache, bundle, ext = tmp_path / "ff", tmp_path / "bundle", tmp_path / "ext.csv"
    cache.mkdir()
    bundle.mkdir()
    rng = np.random.default_rng(2)
    for lv in ("c23", "c40"):
        rows = []
        for split in ("val", "test"):
            for i in range(40):
                lab = int(i % 5 != 0)
                rows.append({"uid": f"{split}{i}", "label": lab, "group": f"g{i // 2}", "method": "x", "split": split,
                             "p": float(np.clip(rng.normal(0.75 if lab else 0.3, 0.15), 0.01, 0.99)), "trained_on": lv, "evaluated_on": lv})
        pd.DataFrame(rows).to_csv(cache / f"finetune_preds_{lv}.csv", index=False)
    joblib.dump({"levels": ["c23", "c40"], "calibrators": {lv: {"a": 1.0, "b": 0.0, "threshold": 0.5} for lv in ("c23", "c40")}},
                bundle / "bundle.joblib")
    pd.DataFrame({"path": [f"v/{i:02d}__x.mp4" for i in range(30)], "label": [i % 2 for i in range(30)], "status": ["ok"] * 29 + ["abstained"],
                  "score": [0.8 if i % 2 else 0.3 for i in range(30)]}).to_csv(ext, index=False)
    r = subprocess.run([sys.executable, "scripts/eval_metrics.py", "--cache", str(cache), "--bundle", str(bundle), "--ext", f"Ext={ext}",
                        "--boot", "30", "--out", str(tmp_path / "rep")], capture_output=True, text=True, cwd=Path(__file__).parent.parent)
    assert r.returncode == 0, r.stderr
    m = pd.read_csv(tmp_path / "rep" / "metrics.csv")
    assert list(m.set) == ["FaceForensics++ c23 test", "FaceForensics++ c40 test", "Ext"] and m.loc[2, "eer"] == 0.0
    assert (tmp_path / "rep" / "reliability.svg").exists() and "Equal-error rate" in r.stdout
