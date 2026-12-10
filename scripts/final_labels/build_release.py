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
  release.json                                    what this release is: id, code commit, gold version, inputs
  SHA256SUMS                                      sha256 of every file above

The release id is the folder's date (final_labels_<id>, or RELEASE_ID). Afterwards tag the commit
(`git tag -a labels/<id> <sha>`) and add the release to configs/versions.json (docs/VERSIONS.md).
"""
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage", "Ignore (partial scan)"]
HOME = Path(os.environ.get("FINAL_RUN_HOME", str(Path.home() / "final_run")))   # ~/review_fix for the 2026-10-19 run


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gold_version(gold_dir: Path):
    """The gold version of a gold folder's name: labels_final is v1, labels_final_v<N> is N (None for another name)."""
    m = re.fullmatch(r"labels_final(?:_v(\d+))?", Path(gold_dir).name)
    return (int(m.group(1)) if m.group(1) else 1) if m else None


def manifest(out: Path, sha: str, gold_final: Path, n_logs: int, n_gold: int) -> dict:
    """release.json: the release's id, code and inputs, and its entry in configs/versions.json if it has one."""
    rid = os.environ.get("RELEASE_ID") or out.name.replace("final_labels_", "")
    doc = {"release": rid, "built": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code_commit": sha,
           "gold_dir": str(gold_final), "gold_version": gold_version(gold_final),
           "previous_gold_dir": os.environ.get("GOLD_PREV"), "pins": os.environ.get("PINS_FILE"),
           "labels": dict(enumerate(NAMES)), "logs": n_logs, "gold_parts": n_gold, "run_home": str(HOME)}
    try:
        from wood_seg import versions
        doc["package_version"] = versions.package_version()
        doc["registry"] = versions.release(rid)
    except (ImportError, KeyError, OSError, ValueError):
        pass
    return doc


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
                         (d / "meta.json", "meta.json")):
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
    n_gold = len(list((out / "gold").glob("*.nii.gz")))
    (out / "release.json").write_text(json.dumps(manifest(out, sha, gold_final, len(cases), n_gold), indent=1) + "\n")
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out)}\n" for p in files))
    print(f"release: {len(files)} files -> {out}")


if __name__ == "__main__":
    main()
