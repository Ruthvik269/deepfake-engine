import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from engine.bundle import Bundle                            # noqa: E402
from engine.bundle_builder import build_bundle               # noqa: E402
from test_engine_bundle import make_cache                    # noqa: E402

ROOT = Path(__file__).parent.parent


def test_old_bundles_are_resnet18_and_new_ones_record_their_network(tmp_path):
    make_cache(tmp_path / "cache")
    build_bundle(tmp_path / "cache", tmp_path / "old")
    assert Bundle.load(tmp_path / "old").arch == "resnet18"
    import joblib
    d = joblib.load(tmp_path / "old" / "bundle.joblib")
    d.pop("arch")
    joblib.dump(d, tmp_path / "old" / "bundle.joblib")                       # a bundle made before the field existed
    assert Bundle.load(tmp_path / "old").arch == "resnet18"
    alt = tmp_path / "alt"
    alt.mkdir()
    for lv in ("c23", "c40"):
        p = pd.read_csv(tmp_path / "cache" / f"finetune_preds_{lv}.csv")
        p.assign(p=1 - p.p).to_csv(alt / f"finetune_preds_{lv}.csv", index=False)  # a different network's predictions
        (alt / f"net_{lv}.pt").write_bytes(b"other")
    meta = build_bundle(tmp_path / "cache", tmp_path / "new", arch="efficientnet_b0", preds_dir=alt,
                        weights={lv: alt / f"net_{lv}.pt" for lv in ("c23", "c40")})
    b = Bundle.load(tmp_path / "new")
    assert b.arch == "efficientnet_b0" and meta["arch"] == "efficientnet_b0" and (tmp_path / "new" / "cnn_c23.pt").read_bytes() == b"other"
    assert meta["reference"]["c23"]["auc_test"] < 0.5                        # calibrated on the given predictions, not the cache's


def test_pipeline_steps_never_write_the_demo_bundle():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ra", ROOT / "scripts" / "retrain_all.py")
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    s = ra.build_arch_steps("efficientnet_b0", "models/bundle_v3", tag="effb0")
    names = [n for n, _ in s]
    assert names == ["effb0_c23", "effb0_c40", "build_bundle_effb0", "validate_c23_effb0", "validate_c40_effb0", "external_dfd_effb0",
                     "external_celebdf_effb0"]
    args = dict(s)
    assert args["effb0_c40"][-1] == "--external" and "c40" in args["effb0_c40"]
    assert "models/bundle" not in [x for cmd in args.values() for x in cmd]
    assert args["validate_c23_effb0"][-1] == "cache/baselines/efficientnet_b0_preds" and args["external_dfd_effb0"][-1] == "models/bundle_v3"
    with pytest.raises(ValueError, match="must not overwrite"):
        ra.build_arch_steps(out="models/bundle")


def test_build_bundle_script_refuses_the_demo_bundle_and_missing_weights(tmp_path):
    r = subprocess.run([sys.executable, "scripts/build_bundle.py", "--arch", "efficientnet_b0", "--weights-dir", str(tmp_path), "--out", "models/bundle"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "refusing to overwrite" in r.stderr
    r = subprocess.run([sys.executable, "scripts/build_bundle.py", "--arch", "efficientnet_b0", "--weights-dir", str(tmp_path), "--out", str(tmp_path / "b")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "missing weights" in r.stderr


def test_compare_bundles_reads_logs_and_external_files(tmp_path):
    logs, ext = tmp_path / "logs", tmp_path / "ext"
    logs.mkdir()
    ext.mkdir()
    for lv, tag, auc in (("c23", "new", 0.985), ("c23", "effb0", 0.990), ("c40", "new", 0.897), ("c40", "effb0", 0.910)):
        (logs / f"validate_{lv}_{tag}.log").write_text(f"700 test videos\nengine AUC: {auc}; at its threshold: catches 90% of fakes, flags 2% of real videos\n")
    rng = np.random.default_rng(0)
    for name in ("dfd", "celebdf"):
        for tag, sep in (("full", 0.5), ("effb0", 1.5)):
            lab = np.r_[np.zeros(40), np.ones(40)].astype(int)
            sc = 1 / (1 + np.exp(-(sep * (lab - 0.5) * 2 + rng.normal(0, 1, 80))))
            pd.DataFrame({"path": [f"v/{i // 2:02d}__x.mp4" for i in range(80)], "label": lab, "status": "ok", "score": sc,
                          "verdict": np.where(sc > 0.5, "likely manipulated", "no manipulation detected")}).to_csv(ext / f"{name}_{tag}.csv", index=False)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_bundles.py"), "--logs", str(logs), "--ext", str(ext), "--boot", "20"],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    T = pd.read_csv(tmp_path / "reports" / "compare_bundles.csv")
    assert len(T) == 8 and T.AUC.notna().all()
    c40 = T[T["test set"].str.contains("c40")].set_index("bundle")
    assert c40.loc["current", "AUC"] == 0.897 and c40.loc["new", "AUC"] == 0.91
    cd = T[T["test set"].str.startswith("Celeb")].set_index("bundle")
    assert cd.loc["new", "AUC"] > cd.loc["current", "AUC"] and "missing" not in r.stdout


def test_engine_and_gradcam_follow_the_bundle_network(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from engine.engine import Engine
    from engine.explain import cam_layer, gradcam
    from engine.training.finetune import build_classifier
    make_cache(tmp_path / "cache")
    for lv in ("c23", "c40"):
        torch.save(build_classifier("efficientnet_b0", pretrained=False).state_dict(), tmp_path / "cache" / "models" / f"eff_{lv}.pt")
    build_bundle(tmp_path / "cache", tmp_path / "b", arch="efficientnet_b0", weights={lv: tmp_path / "cache" / "models" / f"eff_{lv}.pt" for lv in ("c23", "c40")})
    e = Engine(tmp_path / "b", device="cpu")
    m, dev = e._model("c23")
    assert type(m).__name__ == "EfficientNet" and dev == "cpu"
    crops = np.random.default_rng(0).integers(0, 255, (2, 224, 224, 3), dtype=np.uint8)
    assert e._score_crops("c23", crops).shape == (2,)
    cams = e._cams("c23", crops)
    assert cams.shape == (2, 224, 224) and np.isfinite(cams).all() and cams.max() <= 1
    assert cam_layer(build_classifier("resnet18", pretrained=False)) is not None
    with pytest.raises(ValueError, match="no Grad-CAM layer"):
        cam_layer(torch.nn.Linear(2, 2))
    _ = gradcam


def test_build_bundle_script_writes_predictions_and_a_working_bundle(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from engine.training.finetune import build_classifier
    from test_faceforensics_and_baseline import build_tree
    from test_finetune_helpers import fake_cache
    make_cache(tmp_path / "cache")                                           # frame features for the quality and frequency parts
    import shutil
    build_tree(tmp_path / "ff", (6, 3, 3))
    for d in list((tmp_path / "ff").rglob("c23")):                          # the helper makes c23 only: add the same videos at c40
        shutil.copytree(d, d.parent / "c40")
    fake_cache(tmp_path / "ff", tmp_path / "cache", compression="c23")
    fake_cache(tmp_path / "ff", tmp_path / "cache", compression="c40")
    wd = tmp_path / "w"
    wd.mkdir()
    for lv in ("c23", "c40"):
        torch.save(build_classifier("efficientnet_b0", pretrained=False).state_dict(), wd / f"efficientnet_b0_{lv}.pt")
    cmd = [sys.executable, str(ROOT / "scripts" / "build_bundle.py"), "--arch", "efficientnet_b0", "--weights-dir", str(wd),
           "--out", str(tmp_path / "v3"), "--cache", str(tmp_path / "cache"), "--root", str(tmp_path / "ff")]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-800:]
    P = pd.read_csv(wd / "efficientnet_b0_preds" / "finetune_preds_c40.csv")
    assert set(P.split) == {"val", "test"} and set(P.trained_on) == {"c40"} and P.p.between(0, 1).all()
    assert Bundle.load(tmp_path / "v3").arch == "efficientnet_b0" and "network: efficientnet_b0" in r.stdout
    r2 = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path)
    assert r2.returncode == 0 and r2.stdout.count("reusing") == 2                # predictions are not recomputed
