r"""Multi-person test with known answers: FaceForensics++ test videos side by side, analysed one person at a time.
  python scripts/splitscreen_test.py --smoke          # 6 composites, to check that everything works
  python scripts/splitscreen_test.py                  # 40 real+fake and 20 real+real composites (about 10-20 minutes)
Builds the videos once (cache/splitscreen; reused on later runs), then runs Engine.analyze_faces on each composite and Engine.analyze on each
video re-encoded alone with the same settings. Reports: how often both people are found and judged, per-face AUC side by side and alone,
whether the fake person is the most suspicious one, and how often a composite or a single real video is flagged."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.data.faceforensics import scan_videos                                   # noqa: E402
from engine.external import require_real_videos                                     # noqa: E402
from engine.splitscreen import compose, pick_pairs, reencode, side_of, summarize    # noqa: E402

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **k):
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/FaceForensics")
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--out", default="cache/splitscreen")
    ap.add_argument("--bundle", default="models/bundle")
    ap.add_argument("--n-mixed", type=int, default=40)
    ap.add_argument("--n-control", type=int, default=20)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n_mixed, a.n_control, a.boot, a.out = 4, 2, 30, a.out + "_smoke"
    df = scan_videos(a.root, a.compression)
    test = df[df.split == "test"]
    require_real_videos(test.path)
    pairs = pick_pairs(test, a.n_mixed, a.n_control, a.seed)
    out = Path(a.out)
    (out / "composites").mkdir(parents=True, exist_ok=True)
    (out / "singles").mkdir(parents=True, exist_ok=True)
    print(f"building {len(pairs)} side-by-side videos and their single versions in {out} (existing files are reused) ...")
    singles = {}
    for i, p in enumerate(tqdm(pairs, desc="build")):
        p["composite"] = str(out / "composites" / f"c{i:03d}.mp4")
        if not Path(p["composite"]).exists():
            compose(p["left_path"], p["right_path"], p["composite"], a.height, a.seconds)
        for side in ("left", "right"):
            uid = p[f"{side}_uid"]
            dst = out / "singles" / (uid.replace("/", "__") + ".mp4")
            if not dst.exists():
                reencode(p[f"{side}_path"], dst, a.height, a.seconds)
            singles[uid] = {"uid": uid, "label": p[f"{side}_label"], "group": p[f"{side}_group"], "path": str(dst)}
    pd.DataFrame(pairs).to_csv(out / "manifest.csv", index=False)

    from engine.engine import Engine
    eng = Engine(a.bundle)
    face_rows, comp_rows = [], []
    for p in tqdm(pairs, desc="side by side"):
        cap = cv2.VideoCapture(p["composite"])
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()
        r = eng.analyze_faces(p["composite"])
        sides = set()
        for f in r.get("faces", []):
            side = side_of(f["face"]["box"], width)
            sides.add(side)
            face_rows.append({"composite": p["composite"], "side": side, "label": p[f"{side}_label"], "group": p[f"{side}_group"],
                              "uid": p[f"{side}_uid"], "score": f["score"], "band": (f.get("band") or {}).get("name"),
                              "most_suspicious": f["face"]["person"] == r.get("most_suspicious")})
        comp_rows.append({"composite": p["composite"], "kind": p["kind"], "fake_side": p["fake_side"], "method": p["method"],
                          "n_judged": len(r.get("faces", [])), "sides_found": len(sides),
                          "flagged": bool(r.get("status") == "ok" and r.get("verdict") == "likely manipulated")})
    single_rows = []
    for s in tqdm(list(singles.values()), desc="alone"):
        r = eng.analyze(s["path"], with_pulse=False)
        ok = r["status"] == "ok"
        single_rows.append({**s, "score": r["score"] if ok else np.nan, "flagged": bool(ok and r["verdict"] == "likely manipulated")})
    faces, comps, sing = pd.DataFrame(face_rows), pd.DataFrame(comp_rows), pd.DataFrame(single_rows)
    for name, d in (("faces", faces), ("composites", comps), ("singles", sing)):
        d.to_csv(out / f"results_{name}.csv", index=False)
    s = summarize(faces, comps, sing, a.boot)

    def ci(t):
        return f"{t[0]:.3f} ({t[1]:.3f} to {t[2]:.3f})" if isinstance(t, tuple) and len(t) == 3 else "n/a"

    def rate(t):
        return f"{t[0]:.0%} of {t[1]}" if isinstance(t, tuple) and t[1] else "n/a"
    print("\nside-by-side test (FaceForensics++ test videos, re-encoded at H.264 CRF 23)")
    print(f"  composites: {s['composites']}")
    print(f"  both people found and judged: {s['both_people_judged']:.0%}")
    print(f"  per-face AUC side by side: {ci(s.get('face_auc_side_by_side'))}")
    print(f"  per-face AUC alone (same videos, same encoding): {ci(s.get('face_auc_alone'))}")
    print(f"  agreement of each face's score with its score alone (Spearman): {s['score_agreement_spearman']:.2f}")
    print(f"  real+fake: the fake person is the most suspicious one in {rate(s['fake_person_is_most_suspicious'])} composites")
    print(f"  flagged at the engine's threshold: real+fake {rate(s['flagged_real+fake'])}, real+real {rate(s['flagged_real+real'])}, "
          f"single real videos {rate(s['flagged_real_alone'])}")
    print(f"\nper-row results in {out}\\results_*.csv")


if __name__ == "__main__":
    main()
