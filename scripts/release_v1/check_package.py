#!/usr/bin/env python3
"""Checks a built package (and its Zenodo set) before the upload. Exit status 1 when anything must be fixed.

    python check_package.py PACKAGE_DIR [--zenodo PACKAGE_DIR.zenodo] [--draft] [--no-hash]

Checks:
  - layout: the files and folders README.md describes and nothing else; the same files in every folder of train/ and test/;
  - documents: no template placeholder left ({NAME}), no TODO or "in progress" stand-in text, no release-candidate
    version, a DOI in CITATION.cff and README.md (--draft skips these two), every file a document names exists;
  - privacy: no home paths, e-mail addresses, user names or cluster host names in any text file;
  - files: SHA256SUMS.txt lists every file, and each one matches (--no-hash skips the hashing);
  - splits: every case of splits.json is in the package, the official test set has no tree of the training logs
    except the one disclosed (dub_1 in S6), cv_stems never splits a tree, each fold list covers every log once;
  - tables: overview.csv and class_volumes.csv have one row per folder, tables/README.md explains every column;
  - the Zenodo set: flat (Zenodo keeps no folders), the zips together hold every file of the package once with the same
    checksum (the sample zip repeats some), each below 4 GiB; croissant.json lists every file and agrees with README.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

TOP = {"README.md", "LICENSE.md", "CITATION.cff", "CHANGELOG.md", "SHA256SUMS.txt", "train", "test", "docs", "tables",
       "benchmark", "viewer", "labelling_records"}
NEEDED = ("docs/DATASHEET.md", "docs/LABELLING.md", "docs/BENCHMARK.md", "docs/overview.jpg", "tables/README.md",
          "tables/overview.csv", "tables/class_volumes.csv", "tables/conventions.csv", "tables/label_changes.csv",
          "tables/scan_settings.csv", "tables/stems.json", "benchmark/splits.json", "benchmark/evaluate.py",
          "benchmark/dataset.json", "viewer/view_log.py", "labelling_records/README.md")
VOLUMES = {"train": {"ct.nii.gz", "labels.nii.gz", "labels_benchmark.nii.gz", "convention_mask.nii.gz"},
           "test": {"ct.nii.gz", "labels.nii.gz", "labels_hand.nii.gz"}}
TEXT = (".md", ".csv", ".json", ".cff", ".txt", ".py", ".ctbl")
PRIVATE = [r"/home/\w+", r"C:\\Users", r"[\w.+-]+@(?!example)[\w-]+\.[\w.]+", r"morgaoli", r"olixandr",
           r"cluster\.in\.fit", r"cf-(frontend|prod)"]
STANDIN = [r"\bin progress\b", r"are added when", r"\[TITLE TO CHECK\]", r"\\todo", r"\bTODO\b", r"\bXXX\b"]
DISCLOSED_OVERLAP = {"dub_1"}         # README and splits.json say dub_1 shares tree S6 with DUB_10/DUB_19
ZIP_MAX = 2 ** 32 - 1


def sha256(f) -> str:
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1 << 20), b""):
        h.update(b)
    return h.hexdigest()


def log_of(case: str) -> str:
    return re.sub(r"_part\d+$", "", case)


def rows_of(p: Path) -> list:
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def check(pkg: Path, zenodo: Path | None, draft: bool, hashes: bool) -> list[str]:
    bad: list[str] = []
    # layout
    have = {p.name for p in pkg.iterdir()}
    bad += [f"missing {n}" for n in sorted(TOP - have)] + [f"unexpected {n}" for n in sorted(have - TOP)]
    bad += [f"missing {n}" for n in NEEDED if not (pkg / n).exists()]
    cases = {s: {p.name for p in (pkg / s).iterdir()} if (pkg / s).is_dir() else set() for s in VOLUMES}
    for s, want in VOLUMES.items():
        for c in sorted(cases[s]):
            got = {p.name for p in (pkg / s / c).iterdir()}
            if got != want:
                bad.append(f"{s}/{c}: missing {sorted(want - got)}, unexpected {sorted(got - want)}")
    # documents
    for p in sorted(p for p in pkg.rglob("*") if p.is_file() and p.suffix in TEXT):
        name, t = str(p.relative_to(pkg)), p.read_text(errors="replace")
        line = lambda m: t[: m.start()].count("\n") + 1  # noqa: B023, E731
        own = p.suffix in (".md", ".cff") and not p.name.startswith("history_")       # the history is kept as written
        if own:
            bad += [f"{name}: placeholder {m} not filled" for m in sorted(set(re.findall(r"\{[A-Z][A-Z0-9_]+\}", t)))]
            bad += [f"{name}:{line(m)}: stand-in text {m.group(0)!r}" for pat in STANDIN for m in re.finditer(pat, t)]
            for ref in sorted(set(re.findall(r"`((?:docs|tables|benchmark|viewer|labelling_records|train|test)/[\w./-]+\.\w+)`", t))):
                if not (pkg / ref).exists():
                    bad.append(f"{name}: names {ref}, which is not in the package")
        bad += [f"{name}:{line(m)}: private detail {m.group(0)!r}" for pat in PRIVATE for m in re.finditer(pat, t)
                if "noreply" not in m.group(0)]
    text = lambda n: (pkg / n).read_text() if (pkg / n).exists() else ""  # noqa: E731
    readme, cff = text("README.md"), text("CITATION.cff")
    ds, sp = (json.loads(text(f"benchmark/{n}.json") or "{}") for n in ("dataset", "splits"))
    if not draft:
        if re.search(r"-rc\d|rc\d+$", str(ds.get("version", ""))):
            bad.append(f"dataset.json: release-candidate version {ds.get('version')}")
        if not re.search(r"^doi:\s*\"?10\.\d+/", cff, re.M):
            bad.append("CITATION.cff: no doi (reserve it on Zenodo, rebuild the documents with --doi)")
        if "doi.org/10." not in readme:
            bad.append("README.md: no DOI link")
        if not re.search(r"^date-released:", cff, re.M):
            bad.append("CITATION.cff: no date-released (--date)")
    # files and checksums
    listed = dict(reversed(ln.split("  ", 1)) for ln in text("SHA256SUMS.txt").splitlines())
    there = {str(p.relative_to(pkg)) for p in pkg.rglob("*") if p.is_file()} - {"SHA256SUMS.txt"}
    bad += [f"SHA256SUMS.txt lists {n}, which is missing" for n in sorted(set(listed) - there)]
    bad += [f"{n} is not in SHA256SUMS.txt" for n in sorted(there - set(listed))]
    for n in sorted(there & set(listed)) if hashes else []:
        with open(pkg / n, "rb") as f:
            if sha256(f) != listed[n]:
                bad.append(f"{n}: checksum differs from SHA256SUMS.txt")
    # splits
    logs, parts = set(ds.get("train", [])), set(ds.get("test", []))
    for s, names in (("train", logs), ("test", parts)):
        if names != cases[s]:
            bad.append(f"dataset.json and {s}/ differ: {sorted(names ^ cases[s])[:5]}")
    for k, v in sp.items():
        if k.startswith("_"):
            continue
        for fold in (v if v and isinstance(v[0], dict) else [{"set": v}]):
            bad += [f"splits.json {k}: {c} is not in the package" for side in ("train", "test", "set")
                    for c in fold.get(side, []) if c not in logs | parts]
    overview = rows_of(pkg / "tables" / "overview.csv")
    stem = {c: s for s, cs in json.loads(text("tables/stems.json") or "{}").get("stems", {}).items() for c in cs}
    train_stems = {stem[c] for c in sp.get("train", []) if c in stem}
    disclosed = DISCLOSED_OVERLAP | {r["log"] for r in overview if r["scan_name"] in DISCLOSED_OVERLAP}
    for c in sorted({log_of(c) for c in sp.get("test", []) if stem.get(log_of(c)) in train_stems} - disclosed):
        bad.append(f"splits.json official: test log {c} shares stem {stem[c]} with training logs (undisclosed)")
    for f in sp.get("cv_stems", []):
        both = {stem[c] for c in f["train"] if c in stem} & {stem[c] for c in f["test"] if c in stem}
        if both:
            bad.append(f"splits.json cv_stems fold {f['fold']}: stems {sorted(both)} on both sides")
    for k in ("cv_stems", "cv_logs"):
        if k in sp and sorted(c for f in sp[k] for c in f["test"]) != sorted(logs):
            bad.append(f"splits.json {k}: the test folds do not cover every log exactly once")
    # tables
    explained = text("tables/README.md")
    for name in ("overview.csv", "class_volumes.csv"):
        got = [(r["set"], r["case"]) for r in rows_of(pkg / "tables" / name)]
        if sorted(got) != sorted((s, c) for s in cases for c in cases[s]):
            bad.append(f"tables/{name}: not one row per folder of train/ and test/")
    for name in ("overview.csv", "conventions.csv"):
        for col in (rows_of(pkg / "tables" / name) or [{}])[0]:
            if f"`{col}`" not in explained:
                bad.append(f"tables/README.md does not explain the column {col} of {name}")
    if zenodo:
        own = {"SHA256SUMS.txt": hashlib.sha256(text("SHA256SUMS.txt").encode()).hexdigest()}
        bad += check_zenodo(zenodo, listed | own, readme, hashes)
    return bad


def check_zenodo(zenodo: Path, listed: dict, readme: str, hashes: bool) -> list[str]:
    if not zenodo.is_dir():
        return [f"no Zenodo set at {zenodo}"]
    bad = [f"Zenodo set: folder {p.name}/ (Zenodo keeps flat file names)" for p in zenodo.iterdir() if p.is_dir()]
    count: dict = {}
    for p in sorted(zenodo.glob("*.zip")):
        if p.stat().st_size > ZIP_MAX:
            bad.append(f"{p.name}: over 4 GiB, which old unzip programs cannot open")
        with zipfile.ZipFile(p) as z:
            for info in z.infolist():
                top, _, name = info.filename.partition("/")
                if top != "oak-ct-defects" or name not in listed:
                    bad.append(f"{p.name}: {info.filename} is not a file of the package")
                    continue
                if not p.name.startswith("1_"):
                    count[name] = count.get(name, 0) + 1
                if hashes:
                    with z.open(info) as f:
                        if sha256(f) != listed[name]:
                            bad.append(f"{p.name}: {info.filename} differs from the package")
        if f"`{p.name}`" not in readme and not p.name.startswith("5_"):
            bad.append(f"README.md does not name {p.name}")
    bad += [f"Zenodo set: {n} is in {count.get(n, 0)} zips, expected 1" for n in sorted(listed) if count.get(n, 0) != 1]
    names = {p.name for p in zenodo.iterdir()}
    bad += [f"Zenodo set: missing {n}" for n in ("0_README.md", "0_overview.jpg", "croissant.json") if n not in names]
    if "0_README.md" in names and (zenodo / "0_README.md").read_text() != readme:
        bad.append("Zenodo set: 0_README.md is not the package's README.md")
    if "croissant.json" in names:
        cr = json.loads((zenodo / "croissant.json").read_text())
        objects = {d["name"] for d in cr["distribution"] if d["@type"] == "cr:FileObject" and "containedIn" not in d}
        if objects != names - {"croissant.json"}:
            bad.append(f"croissant.json and the Zenodo set differ: {sorted(objects ^ (names - {'croissant.json'}))}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("package", type=Path)
    ap.add_argument("--zenodo", type=Path, help="default: PACKAGE.zenodo when it exists")
    ap.add_argument("--draft", action="store_true", help="skip the DOI, date and release-candidate checks")
    ap.add_argument("--no-hash", action="store_true", help="skip hashing the volumes (fast)")
    a = ap.parse_args()
    z = a.zenodo or (a.package.parent / (a.package.name + ".zenodo"))
    bad = check(a.package, z if z.exists() or a.zenodo else None, a.draft, not a.no_hash)
    for b in bad:
        print("FIX: " + b)
    print(f"{len(bad)} problem(s) in {a.package}" if bad else f"OK: {a.package}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
