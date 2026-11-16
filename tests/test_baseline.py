import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from engine.training.baseline import compare, wide_table   # noqa: E402
from test_learning_curve import make_set                    # noqa: E402


def test_compare_scores_every_model_on_the_same_sets():
    data = {"FF++ test": make_set(12, seed=1), "external": make_set(10, seed=2)}

    def predict_fn(model, X, dev):                          # the 'good' model reads the label; the 'weak' one is noisier
        clean = 0.1 + 0.8 * (X[:, 0, 0, 0] > 127)
        return clean if model == "good" else np.clip(clean + np.random.default_rng(0).normal(0, 0.6, len(X)), 0, 1)
    R = compare({"good": ("good", "cpu"), "weak": ("weak", "cpu")}, data, predict_fn, n_boot=20)
    assert list(R.model) == ["good", "good", "weak", "weak"] and list(R.set) == ["FF++ test", "external"] * 2
    assert (R[R.model == "good"].auc > 0.99).all() and (R[R.model == "weak"].auc < R[R.model == "good"].auc.values).all()
    assert {"ci_low", "ci_high", "caught_at_5pct", "real", "fake"} <= set(R.columns)
    t = wide_table(R)
    assert list(t.index) == ["good", "weak"] and list(t.columns) == ["FF++ test", "external"] and t.loc["good", "external"] > 0.99


def test_build_classifier_gives_one_logit_for_every_architecture():
    torch = pytest.importorskip("torch")
    from engine.training.finetune import ARCHS, build_classifier
    x = torch.zeros(2, 3, 224, 224)
    sizes = {}
    for arch in ARCHS:
        m = build_classifier(arch, pretrained=False).eval()
        with torch.no_grad():
            assert m(x).shape == (2, 1), arch
        sizes[arch] = sum(p.numel() for p in m.parameters()) / 1e6
    assert 10 < sizes["resnet18"] < 12 and 3.5 < sizes["efficientnet_b0"] < 4.5 and 22 < sizes["resnet50"] < 25
    with pytest.raises(ValueError, match="unknown architecture"):
        build_classifier("vgg99")


def _load_script():
    import importlib.util
    spec = importlib.util.spec_from_file_location("bc", Path(__file__).parent.parent / "scripts" / "baseline_compare.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_run_names_keep_the_first_run_and_separate_seeds():
    bc = _load_script()
    assert bc.run_name("efficientnet_b0", "c23", 0) == "efficientnet_b0_c23"            # the run already done keeps its files
    assert bc.run_name("efficientnet_b0", "c23", 2) == "efficientnet_b0_c23_s2" and bc.run_name("resnet18", "c23", 1) == "resnet18_c23_s1"


def test_summary_counts_the_project_model_once_and_averages_seeds(tmp_path):
    import pandas as pd
    bc = _load_script()
    def rows(model, aucs):
        return [{"model": model, "set": s, "auc": a} for s, a in zip(["FF++ c23 test", "celebdf_img"], aucs)]
    pd.DataFrame(rows("resnet18 (project model)", [0.988, 0.648]) + rows("efficientnet_b0 seed 0", [0.990, 0.732])).to_csv(
        tmp_path / "compare_efficientnet_b0_c23.csv", index=False)
    pd.DataFrame(rows("resnet18 (project model)", [0.988, 0.648]) + rows("efficientnet_b0 seed 1", [0.989, 0.712])).to_csv(
        tmp_path / "compare_efficientnet_b0_c23_s1.csv", index=False)
    pd.DataFrame(rows("resnet18 (project model)", [0.988, 0.648]) + rows("resnet18 seed 1", [0.986, 0.690])).to_csv(
        tmp_path / "compare_resnet18_c23_s1.csv", index=False)
    t = bc.summary_table(tmp_path, "c23")
    assert t.loc[("efficientnet_b0", "celebdf_img"), "runs"] == 2 and abs(t.loc[("efficientnet_b0", "celebdf_img"), "mean AUC"] - 0.722) < 1e-9
    assert t.loc[("resnet18", "celebdf_img"), "runs"] == 2 and t.loc[("resnet18", "celebdf_img"), "min"] == 0.648   # project model once, plus seed 1
