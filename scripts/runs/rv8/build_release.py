"""Step 6: the release folder of the final labels (run from the data repo, after the final rebuild and QA).

python build_release.py <out_dir> <master_sha>
<out_dir>/
  logs/<log>.nii.gz, logs/<log>.seg.nrrd          the 31 unannotated logs (labels 0-7)
  gold/<part>.nii.gz, gold/<part>.seg.nrrd        the 21 annotated parts (labels 0-6)
  overview/<name>.png                             3 planes of each log's final labels
  provenance/<log>/...                            per-log step records; provenance/gold/<part>.build.json
  volumes.csv                                     class volumes per log and part (cm3)
  qa.json                                         QA results per log and part
  README.md                                       label table, conventions, how the labels were made
  SHA256SUMS                                      sha256 of every file above
"""
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage", "Ignore (partial scan)"]
HOME = Path(os.environ.get("FINAL_RUN_HOME", str(Path.home() / "final_run")))   # ~/review_fix for the 2026-10-19 run


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    out = Path(sys.argv[1])
    sha = sys.argv[2]
    from wood_seg.inference.slicer import to_slicer

    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "gold").mkdir(parents=True, exist_ok=True)
    (out / "overview").mkdir(parents=True, exist_ok=True)
    rows, qa = [], {}
    cases = sorted(d for d in Path("data/annotation/cases").iterdir() if (d / "meta.json").exists())
    for d in cases:
        case = d.name
        for suf in (".nii.gz", ".seg.nrrd"):
            shutil.copy2(d / "final" / f"{case}{suf}", out / "logs" / f"{case}{suf}")
        pdir = out / "provenance" / case
        pdir.mkdir(parents=True, exist_ok=True)
        for src, dst in ((d / "final" / "provenance.json", "provenance.json"), (d / "background.json", "background.json"),
                         (d / "valid_range.json", "valid_range.json"), (d / "bark" / "status.json", "bark_status.json"),
                         (d / "rot" / "status.json", "rot_status.json"), (d / "crack" / "status.json", "crack_status.json"),
                         (d / "crack" / "stats.json", "crack_stats.json"), (d / "knot" / "applied.json", "knot_applied.json"),
                         (d / "meta.json", "meta.json"), (d / "pins.json", "pins.json"),
                         (d / "bark" / "refine.json", "bark_refine.json")):
            if src.exists():
                shutil.copy2(src, pdir / dst)
        q = json.loads((HOME / "qa" / f"{case}.qa.json").read_text())
        qa[case] = q
        rows.append({"name": case, "kind": "log", **{NAMES[c]: q["volume_cm3"][str(c)] for c in range(8)}})
        ov = HOME / "overview" / f"{case}.png"
        if ov.exists():
            shutil.copy2(ov, out / "overview" / ov.name)
    gold_final = Path(os.environ.get("GOLD_FINAL", "data/raw/labels_final"))
    gold_report = Path(os.environ.get("GOLD_REPORT", "data/annotation/final_gold"))
    for p in sorted(gold_final.glob("*.nii.gz")):
        part = p.name[: -len(".nii.gz")]
        shutil.copy2(p, out / "gold" / p.name)
        to_slicer(out / "gold" / p.name, out / "gold" / f"{part}.seg.nrrd")
        b = gold_report / f"{part}.build.json"
        if b.exists():
            (out / "provenance" / "gold").mkdir(parents=True, exist_ok=True)
            shutil.copy2(b, out / "provenance" / "gold" / b.name)
        qf = HOME / "qa" / f"{part}.qa.json"
        if qf.exists():
            q = json.loads(qf.read_text())
            qa[part] = q
            rows.append({"name": part, "kind": "gold", **{NAMES[c]: q["volume_cm3"][str(c)] for c in range(8)}})
            ov = HOME / "overview" / f"{part}.png"
            if ov.exists():
                shutil.copy2(ov, out / "overview" / ov.name)
    with open(out / "volumes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "kind"] + NAMES)
        w.writeheader()
        w.writerows(rows)
    (out / "qa.json").write_text(json.dumps(qa, indent=1))
    readme = Path(__file__).with_name(os.environ.get("RELEASE_README", "RELEASE_README.md")).read_text().replace("{SHA}", sha)
    (out / "README.md").write_text(readme)
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out)}\n" for p in files))
    print(f"release: {len(files)} files -> {out}")


if __name__ == "__main__":
    main()
