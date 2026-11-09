r"""Extract only a balanced sample of DF-Platter from its zip, instead of the whole archive (Set A alone has about 130,000 fakes).
  python scripts/dfplatter_extract.py --zip D:\downloads\c23.zip --plan-only              # see what would be extracted (no password needed)
  python scripts/dfplatter_extract.py --zip D:\downloads\c23.zip --password <password>    # extract it into data\DF-Platter
Picks --per-class real videos (spread over resolution and gender) and --per-class single-subject Set A fakes (spread over method,
resolution and gender), with a fixed seed. If Python cannot open this zip's encryption, it writes the file list and prints the 7-Zip
command that extracts exactly those files. Then run:  python scripts/evaluate_external.py --name dfplatter --dfplatter <folder it prints>
Licence: non-commercial research only, no redistribution, cite the paper in any public work."""
import argparse
import zipfile
from pathlib import Path

import pandas as pd

from engine.dfplatter import CITATION, METHODS, _stratified, attributes
from engine.external import VIDEO_EXT


def plan(names, per_class: int = 200, seed: int = 0) -> list[str]:
    """Archive member names to extract: a balanced sample of real videos and single-subject Set A fakes."""
    rows = []
    for n in names:
        if Path(n).suffix.lower() not in VIDEO_EXT:
            continue
        a = attributes(n)
        if a["set"] not in ("real", "SetA") or a["resolution"] is None or a["gender"] is None:
            continue
        if a["set"] == "SetA" and a["method"] not in METHODS:
            continue
        rows.append({"name": n, "label": 0 if a["set"] == "real" else 1, **a})
    if not rows:
        return []
    df = pd.DataFrame(rows)
    pick = pd.concat([_stratified(df[df.label == 0], per_class, ["resolution", "gender"], seed),
                      _stratified(df[df.label == 1], per_class, ["method", "resolution", "gender"], seed)])
    return sorted(pick.name)


def top_folder(names) -> str:
    """The folder that holds real/ and SetA/ inside the archive (for example 'c23'), or '' if they are at the top."""
    for n in names:
        parts = Path(n.replace("\\", "/")).parts
        low = [p.lower() for p in parts]
        for key in ("real", "seta"):
            if key in low:
                return "/".join(parts[:low.index(key)])
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default="data/DF-Platter")
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--password", default=None)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    with zipfile.ZipFile(a.zip) as z:
        names = z.namelist()
        chosen = plan(names, a.per_class, a.seed)
        if not chosen:
            raise SystemExit("no DF-Platter real/ or SetA/ videos found in this archive; check that it is c0.zip, c23.zip or c40.zip")
        att = pd.DataFrame([{"label": "fake" if attributes(n)["set"] == "SetA" else "real", **attributes(n)} for n in chosen])
        print(f"{len(names)} files in the archive; chosen {len(chosen)}:")
        print(att.groupby(["label", "method", "resolution", "gender"]).size().to_string())
        size_gb = sum(z.getinfo(n).file_size for n in chosen) / 1e9
        print(f"about {size_gb:.1f} GB once extracted")
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        listfile = out / "dfplatter_files.txt"
        listfile.write_text("\n".join(chosen) + "\n", encoding="utf-8")
        target = out / top_folder(chosen) if top_folder(chosen) else out
        if a.plan_only:
            print(f"plan only: the file list is in {listfile}")
            return
        try:
            for i, n in enumerate(chosen, 1):
                z.extract(n, out, pwd=a.password.encode() if a.password else None)
                if i % 50 == 0:
                    print(f"  extracted {i}/{len(chosen)}")
        except (NotImplementedError, RuntimeError, zipfile.BadZipFile) as e:
            print(f"\nPython could not extract this archive ({type(e).__name__}: {str(e)[:100]}). Use 7-Zip with the same file list:")
            print(f'  "C:\\Program Files\\7-Zip\\7z.exe" x "{a.zip}" -o"{out}" -p<password> @"{listfile}"')
            print(f"then evaluate with:  python scripts/evaluate_external.py --name dfplatter --dfplatter \"{target}\"")
            return
    print(f"done. Evaluate with:  python scripts/evaluate_external.py --name dfplatter --dfplatter \"{target}\"")
    print("Any public work using these results must cite: " + CITATION)


if __name__ == "__main__":
    main()
