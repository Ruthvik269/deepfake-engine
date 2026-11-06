import numpy as np
import pandas as pd

from engine.external import evaluate, group_of, scan_dirs


def test_scan_dirs_labels_limit_and_extensions(tmp_path):
    for sub, n in (("real", 6), ("fake", 9)):
        d = tmp_path / sub / "deep"
        d.mkdir(parents=True)
        for i in range(n):
            (d / f"clip{i}.mp4").touch()
        (d / "notes.txt").touch()
    df = scan_dirs([tmp_path / "real"], [tmp_path / "fake"])
    assert (df.label == 0).sum() == 6 and (df.label == 1).sum() == 9 and df.path.str.endswith(".mp4").all()
    lim = scan_dirs([tmp_path / "real"], [tmp_path / "fake"], limit=4)
    assert (lim.label == 0).sum() == 4 and (lim.label == 1).sum() == 4
    assert scan_dirs([tmp_path / "real"], [tmp_path / "fake"], limit=4).path.tolist() == lim.path.tolist()      # fixed seed


def test_group_of():
    assert group_of("x/01__hugging_happy.mp4") == "01" and group_of("x/01_02__scene__abc.mp4") == "01" and group_of("id0_0001.mp4") == "id0"


def rows(n=120, seed=0, abstain=10):
    rng = np.random.default_rng(seed)
    label = (np.arange(n) % 3 != 0).astype(int)
    score = np.clip(0.35 + 0.35 * label + rng.normal(0, 0.15, n), 0.01, 0.99)
    recs = [dict(path=f"/d/{i // 4:02d}__v{i}.mp4", label=int(label[i]), status="ok",
                 verdict="likely manipulated" if score[i] > 0.5 else "no manipulation detected", score=float(score[i]),
                 raw=float(score[i]), detected_level="c23" if i % 2 else "c40", flagged=False) for i in range(n)]
    for i in range(abstain):
        recs[i] = dict(path=recs[i]["path"], label=recs[i]["label"], status="abstained")
    return pd.DataFrame(recs)


def test_evaluate_counts_and_metrics():
    s = evaluate(rows(), n_boot=40)
    assert s["videos"] == 120 and s["abstained_real"] + s["abstained_fake"] == 10
    assert s["scored_real"] + s["scored_fake"] == 110 and s["auc_pooled"]["auc"] > 0.8
    lo, hi = s["auc_pooled"]["ci"]
    assert lo <= s["auc_pooled"]["auc"] <= hi and 0 <= s["false_positive_rate"] <= s["true_positive_rate"] <= 1
    assert set(s["per_level"]) <= {"c23", "c40"} and s["flagged_unfamiliar"] == 0.0
    assert evaluate(rows(), n_boot=0, use_groups=False)["auc_pooled"]["ci"] is None


def test_evaluate_with_only_one_class_scored():
    r = rows(n=40, abstain=0)
    r.loc[r.label == 0, "status"] = "abstained"                       # every real video abstained
    s = evaluate(r, n_boot=20)
    assert "auc_pooled" not in s and s["scored_real"] == 0


def test_scan_list_labels_from_folders_and_reports_missing(tmp_path):
    from engine.external import group_of, scan_list
    root = tmp_path / "Celeb-DF-v2"
    for rel in ("YouTube-real/00170.mp4", "Celeb-real/id0_0000.mp4", "Celeb-synthesis/id0_id16_0000.mp4", "Celeb-synthesis/id1_id2_0003.mp4"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"x")
    lst = root / "List_of_testing_videos.txt"
    lst.write_text("1 YouTube-real/00170.mp4\n1 Celeb-real/id0_0000.mp4\n0 Celeb-synthesis/id0_id16_0000.mp4\n"
                   "0 Celeb-synthesis/id1_id2_0003.mp4\n0 Celeb-synthesis/id9_id9_9999.mp4\n\n")
    df, info = scan_list(lst)
    assert info["listed"] == 5 and info["missing"] == 1 and len(df) == 4
    assert sorted(df.label) == [0, 0, 1, 1]
    assert "1 = real" in info["label_note"]                       # this list numbers real as 1; labels still come from the folders
    by_name = {p.replace("\\", "/").split("/")[-1]: lab for p, lab in zip(df.path, df.label)}
    assert by_name["00170.mp4"] == 0 and by_name["id0_0000.mp4"] == 0 and by_name["id0_id16_0000.mp4"] == 1
    assert sorted(group_of(p) for p in df.path) == ["00170", "id0", "id0", "id1"]


def test_scan_list_accepts_path_first_lines_backslashes_and_limit(tmp_path):
    from engine.external import scan_list
    root = tmp_path / "d"
    names = [f"Celeb-synthesis/id{i}_id9_0000.mp4" for i in range(6)] + [f"Celeb-real/id{i}_0000.mp4" for i in range(6)]
    for rel in names:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"x")
    lst = tmp_path / "list.txt"
    lst.write_text("\n".join(f"{rel.replace('/', chr(92))} {1 if 'real' in rel else 0}" for rel in names))
    df, info = scan_list(lst, root)
    assert len(df) == 12 and info["missing"] == 0 and int((df.label == 1).sum()) == 6
    small, _ = scan_list(lst, root, limit=3)
    assert int((small.label == 0).sum()) == 3 and int((small.label == 1).sum()) == 3


def test_breakdown_separates_real_sources_and_levels():
    import numpy as np
    import pandas as pd
    from engine.external import breakdown
    rng = np.random.default_rng(0)
    rows = []
    for i in range(30):                                             # one real source the model likes, one it confuses with fakes
        rows.append(dict(path=f"C:\\d\\Celeb-real\\id{i}_0000.mp4", label=0, status="ok", score=float(np.clip(rng.normal(0.25, 0.1), 0, 1)), detected_level="c23", via_fallback=0, face_found=12))
        rows.append(dict(path=f"C:\\d\\YouTube-real\\{i:05d}.mp4", label=0, status="ok", score=float(np.clip(rng.normal(0.82, 0.1), 0, 1)), detected_level="c40", via_fallback=12, face_found=12))
        rows.append(dict(path=f"C:\\d\\Celeb-synthesis\\id{i % 10}_id9_{i:04d}.mp4", label=1, status="ok", score=float(np.clip(rng.normal(0.85, 0.08), 0, 1)), detected_level="c23", via_fallback=0, face_found=12))
    rows.append(dict(path="C:\\d\\Celeb-real\\id1_0009.mp4", label=0, status="no_face"))
    B = breakdown(pd.DataFrame(rows), n_boot=30)
    rv = B["real_vs_fakes"].set_index("real source")
    assert rv.loc["Celeb-real", "auc_vs_all_fakes"] > rv.loc["YouTube-real", "auc_vs_all_fakes"] + 0.2
    src = B["sources"].set_index("source")
    assert src.loc["YouTube-real", "median_score"] > src.loc["Celeb-real", "median_score"] and abs(src.loc["Celeb-real"][["high", "middle", "low"]].sum() - 1) < 1e-9
    assert set(B["levels"]["detected level"]) == {"c23", "c40"} and set(B["face_finding"]["face finding"]) == {"mostly direct tracker", "mostly fallback detector"}
    assert int(B["status"].query("status == 'no_face'").videos.sum()) == 1 and B["overall"]["real"] == 60


def test_require_real_videos_stops_on_empty_placeholders(tmp_path):
    import pytest
    from engine.external import require_real_videos
    good = []
    for i in range(5):
        f = tmp_path / f"v{i}.mp4"
        f.write_bytes(b"x" * 5000)
        good.append(f)
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    assert require_real_videos(good + [empty]) == 1                          # one tiny file in six is tolerated
    with pytest.raises(SystemExit, match="emptied to save disk space"):
        require_real_videos([empty] * 4 + good[:1])                         # most files are empty: say so clearly
    with pytest.raises(SystemExit, match="video files are empty"):
        require_real_videos([tmp_path / "missing.mp4"])                      # missing counts as unusable too
    assert require_real_videos([]) == 0


def test_breakdown_reports_auc_by_familiarity_flag():
    import numpy as np
    import pandas as pd
    from engine.external import breakdown
    rng = np.random.default_rng(2)
    rows = []
    for i in range(60):
        flagged = i % 2 == 0                                              # flagged videos are the poorly separated ones in this toy set
        sep = 0.05 if flagged else 0.6
        for label in (0, 1):
            rows.append(dict(path=f"/d/{'Celeb-synthesis' if label else 'Celeb-real'}/id{i}_{label}{i:03d}.mp4", label=label, status="ok",
                             score=float(np.clip(rng.normal(0.5 + (label - 0.5) * sep, 0.15), 0, 1)), detected_level="c23", via_fallback=0, face_found=12,
                             flagged=flagged))
    B = breakdown(pd.DataFrame(rows), n_boot=30)
    fam = B["familiarity"].set_index("engine familiarity check")
    assert set(fam.index) == {"flagged unfamiliar", "not flagged"} and fam.loc["not flagged", "auc"] > fam.loc["flagged unfamiliar", "auc"] + 0.2
    assert breakdown(pd.DataFrame(rows).drop(columns="flagged"), n_boot=10)["familiarity"].empty
