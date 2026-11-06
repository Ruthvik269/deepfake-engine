import numpy as np
import pandas as pd
import pytest

from engine.training.ext_crops import cache_crops, load_external_crops


def make_files(n=8):
    return pd.DataFrame({"path": [f"/d/{'Celeb-synthesis' if i % 2 else 'Celeb-real'}/id{i // 2}_{i:04d}.mp4" for i in range(n)], "label": [i % 2 for i in range(n)]})


def stub(counter):
    def fn(path):
        counter.append(path)
        if path.endswith("_0001.mp4"):
            return np.zeros((0, 224, 224, 3), np.uint8), 0                    # no face
        if path.endswith("_0002.mp4"):
            raise IOError("cannot decode")
        n = 3 if path.endswith("_0003.mp4") else 12                           # too few crops for one video
        return np.full((n, 224, 224, 3), 7, np.uint8), 2
    return fn


def test_cache_records_status_and_resumes(tmp_path):
    files, calls = make_files(), []
    df = cache_crops(files, tmp_path / "ext", stub(calls), log=lambda *a: None, save_every=3)
    st = df.set_index("path").status
    assert st["/d/Celeb-synthesis/id0_0001.mp4"] == "no_face" and st["/d/Celeb-real/id1_0002.mp4"].startswith("failed: OSError")
    assert (df.status == "ok").sum() == 6 and len(calls) == 8
    calls2 = []
    df2 = cache_crops(files, tmp_path / "ext", stub(calls2), log=lambda *a: None)
    assert len(calls2) == 1 and calls2[0].endswith("_0002.mp4")                  # only the failed one is retried
    assert len(df2) == 8 and (tmp_path / "ext" / "index.csv").exists()


def test_load_external_crops_filters_and_limits(tmp_path):
    cache_crops(make_files(), tmp_path / "ext", stub([]), log=lambda *a: None)
    X, m = load_external_crops(tmp_path, "ext", min_found=4)
    assert set(m.uid.map(lambda p: p[-8:-4])) == {"0000", "0004", "0005", "0006", "0007"}      # 0001 no face, 0002 failed, 0003 only 3 crops
    assert m.uid.nunique() == 5 and len(X) == len(m) == 5 * 12 and set(m.method) == {"ext"}
    assert m.groupby("uid").group.first().str.startswith("id").all()
    X2, m2 = load_external_crops(tmp_path, "ext", min_found=4, limit_per_class=1)
    assert m2.drop_duplicates("uid").groupby("label").size().max() == 1
    with pytest.raises(FileNotFoundError, match="cache_external_crops"):
        load_external_crops(tmp_path, "missing")
