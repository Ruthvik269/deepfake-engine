import numpy as np

from engine.training.augment import degrade_batch
from engine.training.finetune import training_batch


def textured(n=6, size=64, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, size, size, 3), dtype=np.uint8)


def laplacian_var(img):
    import cv2
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


def test_scale_zero_leaves_every_crop_untouched_and_shape_is_kept():
    x = textured()
    out = degrade_batch(x, np.random.default_rng(0), scale=0.0)
    assert out.dtype == np.uint8 and out.shape == x.shape and np.array_equal(out, x)
    assert out is not x


def test_full_strength_degrades_detail_and_is_reproducible():
    x = textured()
    a = degrade_batch(x, np.random.default_rng(3), scale=10.0)
    b = degrade_batch(x, np.random.default_rng(3), scale=10.0)
    assert np.array_equal(a, b) and not np.array_equal(a, x)
    assert np.mean([laplacian_var(i) for i in a]) < 0.5 * np.mean([laplacian_var(i) for i in x])      # fine detail is gone
    c = degrade_batch(x, np.random.default_rng(4), scale=10.0)
    assert not np.array_equal(a, c)                                                                    # different random stream, different result


def test_default_strength_degrades_only_some_crops():
    x = textured(n=60, size=32)
    out = degrade_batch(x, np.random.default_rng(0))
    changed = np.array([not np.array_equal(out[i], x[i]) for i in range(len(x))])
    assert 0.5 < changed.mean() < 1.0 and (~changed).sum() >= 1


def test_training_batch_applies_augment_only_when_given():
    X = textured(n=10, size=16)
    idx = np.array([1, 4, 7])
    assert np.array_equal(training_batch(X, idx), X[idx])
    seen = {}

    def aug(xb, rng):
        seen["shape"], seen["rng"] = xb.shape, rng
        return np.zeros_like(xb)
    out = training_batch(X, idx, aug, "stream")
    assert seen == {"shape": (3, 16, 16, 3), "rng": "stream"} and not out.any()
