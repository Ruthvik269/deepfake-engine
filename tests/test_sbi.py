import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from engine.training.generalization import score_sets  # noqa: E402
from engine.training.sbi import ConcatSource, SBISource, face_mask, make_sbi, sbi_meta, validation_set  # noqa: E402
from test_learning_curve import make_set  # noqa: E402

S = 112


def face(seed=0):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 256, (S, S, 3), dtype=np.uint8), (0, 0), 3)


def circle(r=20, n=468):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([S / 2 + r * np.cos(a), S / 2 + r * np.sin(a)], axis=1).astype(np.float32)


def test_face_mask_is_the_hull_of_the_landmarks():
    m = face_mask(circle(30), (S, S))
    assert m.shape == (S, S) and abs(m.sum() - np.pi * 30 ** 2) < 0.06 * np.pi * 30 ** 2
    assert m[0, 0] == 0 and m[S // 2, S // 2] == 1


def test_blend_only_touches_the_face_region_and_ratio_zero_changes_nothing():
    img, lm = face(1), circle(20)
    out = make_sbi(img, lm, np.random.default_rng(0), ratio=1.0, target_aug_prob=0.0)
    yy, xx = np.mgrid[:S, :S]
    dist = np.hypot(yy - S / 2, xx - S / 2)
    diff = np.abs(out.astype(int) - img.astype(int)).sum(2)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert diff[dist > 62].max() == 0                                      # far from the face the image is untouched
    assert diff[dist < 12].mean() > 3                                      # the face itself is altered
    same = make_sbi(img, lm, np.random.default_rng(0), ratio=0.0, target_aug_prob=0.0)
    assert np.array_equal(same, img)                                       # blend ratio 0 returns the original


def test_make_sbi_is_reproducible_and_random():
    img, lm = face(2), circle(25)
    a = make_sbi(img, lm, np.random.default_rng(5))
    assert np.array_equal(a, make_sbi(img, lm, np.random.default_rng(5)))
    assert not np.array_equal(a, make_sbi(img, lm, np.random.default_rng(6)))


def test_sbi_source_reads_like_an_array_of_real_then_blended_rows():
    crops = np.stack([face(i) for i in range(6)])
    lms = np.stack([circle(20)] * 6)
    src = SBISource(crops, lms, seed=0)
    assert len(src) == 12 and src[np.arange(6)].shape == (6, S, S, 3)
    assert np.array_equal(src[np.arange(6)], crops)                        # the first half is the real crops
    fakes = src[np.arange(6, 12)]
    assert all(not np.array_equal(fakes[i], crops[i]) for i in range(6))
    assert not np.array_equal(src[np.array([6])], src[np.array([6])])      # a fresh blend each time a row is read
    mixed = src[np.array([11, 0, 7])]
    assert np.array_equal(mixed[1], crops[0]) and mixed.shape[0] == 3


def test_concat_source_routes_rows_to_the_right_part():
    crops = np.stack([face(i) for i in range(3)])
    src = SBISource(crops, np.stack([circle(20)] * 3), seed=0)
    extra = np.stack([face(10 + i) for i in range(4)])
    cs = ConcatSource(src, extra)
    assert len(cs) == 10
    got = cs[np.array([9, 0, 5, 6, 7])]
    assert np.array_equal(got[0], extra[3]) and np.array_equal(got[1], crops[0]) and np.array_equal(got[3], extra[0]) and np.array_equal(got[4], extra[1])
    assert not np.array_equal(got[2], crops[2])                           # row 5 is a self-blended copy of crop 2


def test_meta_and_fixed_validation_set():
    meta = sbi_meta([7, 8, 9], ["a", "b", "c"])
    assert list(meta.label) == [0, 0, 0, 1, 1, 1] and meta.uid.is_unique and list(meta.method) == ["real"] * 3 + ["sbi"] * 3
    crops = np.stack([face(i) for i in range(4)])
    lms = np.stack([circle(20)] * 4)
    X1, m1 = validation_set(crops, lms, seed=3)
    X2, _ = validation_set(crops, lms, seed=3)
    assert np.array_equal(X1, X2) and len(X1) == 8 and np.array_equal(X1[:4], crops) and m1.uid.is_unique
    assert list(m1.label) == [0] * 4 + [1] * 4 and not np.array_equal(X1[4:], crops)


def test_score_sets_reports_auc_and_catch_rates_per_set():
    data = {"A": make_set(12, seed=1), "B": make_set(14, seed=2)}

    def predict_fn(model, X, dev):
        return 0.1 + 0.8 * (X[:, 0, 0, 0] > 127)
    R = score_sets(None, "cpu", data, predict_fn, n_boot=20)
    assert list(R.set) == ["A", "B"] and (R.auc > 0.99).all() and "caught_at_10pct" in R.columns and (R.real > 0).all() and (R.fake > 0).all()
