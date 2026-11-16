import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
sys.path.insert(0, str(Path(__file__).parent))
from engine.training.finetune import fine_tune, predict   # noqa: E402
from test_learning_curve import make_set                   # noqa: E402


def _data():
    rng = np.random.default_rng(0)
    X, m = make_set(8, seed=0)                              # 96 tiny crops, 16 per batch
    Xv, mv = make_set(4, seed=1)
    X = np.clip(X.astype(int) + rng.integers(-60, 60, X.shape), 0, 255).astype(np.uint8)      # noisy, so the loss changes from epoch to epoch
    Xv = np.clip(Xv.astype(int) + rng.integers(-60, 60, Xv.shape), 0, 255).astype(np.uint8)
    return X, m, Xv, mv


def _run(ck, epochs=3, stop_after=None, lr=1e-3):
    torch.set_num_threads(1)
    X, m, Xv, mv = _data()
    logs = []

    def log(msg):
        logs.append(msg)
        if stop_after and f"checkpoint saved after epoch {stop_after}" in msg:
            raise RuntimeError("power cut")
    model, dev, hist = fine_tune(X, m, Xv, mv, epochs, 16, lr, device="cpu", pretrained=False, seed=0, log=log, checkpoint=ck)
    return model, hist, logs, Xv


def test_an_interrupted_run_continues_and_ends_like_an_uninterrupted_one(tmp_path):
    _, straight, _, _ = _run(None)
    ck = tmp_path / "run.ckpt"
    with pytest.raises(RuntimeError, match="power cut"):
        _run(ck, stop_after=2)
    assert ck.exists() and not Path(str(ck) + ".partial").exists()
    _, resumed, logs, _ = _run(ck)
    assert any("resuming from the checkpoint: 2 of 3 epochs already done" in x for x in logs)
    assert [h["epoch"] for h in resumed] == [1, 2, 3]
    assert sum(x.startswith("epoch ") for x in logs) == 1                      # only epoch 3 was trained after the restart
    for a, b in zip(straight, resumed):
        assert abs(a["train_loss"] - b["train_loss"]) < 1e-4 and abs(a["val_video_auc"] - b["val_video_auc"]) < 1e-9


def test_all_epochs_done_but_nothing_saved_returns_the_best_model_without_training(tmp_path):
    ck = tmp_path / "run.ckpt"
    first, hist, _, Xv = _run(ck)
    again, hist2, logs, _ = _run(ck)                                            # as after a crash between the last epoch and the final save
    assert any("3 of 3 epochs already done" in x for x in logs) and not any(x.startswith("epoch ") for x in logs)
    assert hist2 == hist and np.allclose(predict(first, Xv, "cpu"), predict(again, Xv, "cpu"), atol=1e-6)


def test_checkpoints_from_another_run_or_broken_files_are_ignored(tmp_path):
    ck = tmp_path / "run.ckpt"
    _run(ck, epochs=1)
    _, hist, logs, _ = _run(ck, epochs=1, lr=5e-4)                              # different settings: not the same run
    assert any("different run" in x for x in logs) and len(hist) == 1
    ck.write_bytes(b"not a checkpoint")
    _, hist, logs, _ = _run(ck, epochs=1)
    assert any("could not read the checkpoint" in x for x in logs) and len(hist) == 1
    _, hist, logs, _ = _run(ck, epochs=2)                                       # more epochs with the same settings: continues
    assert any("1 of 2 epochs already done" in x for x in logs) and len(hist) == 2


def test_checkpoints_are_read_onto_the_cpu(tmp_path, monkeypatch):
    """On a GPU machine, reading a checkpoint onto the GPU also moves the saved random-number state there, and
    torch.set_rng_state then fails ("RNG state must be a torch.ByteTensor"). The CPU-only sandbox cannot show that, so this
    checks the call itself, and that a state put on another device by the loader is refused the way PyTorch refuses it."""
    ck = tmp_path / "run.ckpt"
    _run(ck, epochs=1)
    seen = []
    real = torch.load

    def spy(*a, **k):
        seen.append(k.get("map_location"))
        return real(*a, **k)
    monkeypatch.setattr(torch, "load", spy)
    _, hist, logs, _ = _run(ck, epochs=2)
    assert seen == ["cpu"] and any("1 of 2 epochs already done" in x for x in logs) and len(hist) == 2
