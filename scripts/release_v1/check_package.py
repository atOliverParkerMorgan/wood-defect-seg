#!/usr/bin/env python3
"""Checks a built package (and its Zenodo set) before the upload. Exit status 1 when anything must be fixed.

    python check_package.py PACKAGE_DIR [--zenodo PACKAGE_DIR.zenodo] [--draft] [--no-hash]

Checks:
  - documents: no template placeholder left ({NAME}), no "in progress" / "are added when" stand-in text, no
    release-candidate version, a DOI in CITATION.cff and README.md (--draft skips these two);
  - privacy: no home paths, e-mail addresses, user names or cluster host names in the top-level text files;
  - files: every file listed in SHA256SUMS exists and matches (--no-hash skips the hashing), every volume is listed;
  - splits: every case of splits.json is in the package, the official test set has no stem of the training logs
    except the one disclosed (dub_1 in S6), cv_stems never splits a stem, each fold list covers every log once;
  - croissant.json: the review numbers agree with README.md;
  - the Zenodo set: flat (Zenodo keeps no folders), with a tar for every folder of the package.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

TEXT = ("README.md", "CITATION.cff", "LICENSE.md", "CHANGELOG.md", "LABELLING.md", "dataset.json", "croissant.json",
        "splits.json", "evaluate.py")
PRIVATE = [r"/home/\w+", r"C:\\Users", r"[\w.+-]+@(?!example)[\w-]+\.[\w.]+", r"morgaoli", r"olixandr",
           r"cluster\.in\.fit", r"cf-(frontend|prod)"]
STANDIN = [r"\bin progress\b", r"are added when", r"\[TITLE TO CHECK\]", r"\\todo", r"\bTODO\b", r"\bXXX\b"]
DISCLOSED_OVERLAP = {"dub_1"}         # README and splits.json say dub_1 shares stem S6 with DUB_10/DUB_19


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log_of(case: str) -> str:
    return re.sub(r"_part\d+$", "", case)


def check(pkg: Path, zenodo: Path | None, draft: bool, hashes: bool) -> list[str]:
    bad: list[str] = []
    # documents
    for name in TEXT:
        p = pkg / name
        if not p.exists():
            bad.append(f"missing {name}")
            continue
        t = p.read_text(errors="replace")
        if name.endswith((".md", ".cff")):
            for m in sorted(set(re.findall(r"\{[A-Z][A-Z0-9_]+\}", t))):
                bad.append(f"{name}: placeholder {m} not filled")
            for pat in STANDIN:
                for m in re.finditer(pat, t):
                    line = t[: m.start()].count("\n") + 1
                    bad.append(f"{name}:{line}: stand-in text {m.group(0)!r}")
        if name != "LABELLING.md":       # the labelling history keeps internal names on purpose; checked separately
            for pat in PRIVATE:
                for m in re.finditer(pat, t):
                    if "noreply" in m.group(0):
                        continue
                    line = t[: m.start()].count("\n") + 1
                    bad.append(f"{name}:{line}: private detail {m.group(0)!r}")
    readme = (pkg / "README.md").read_text() if (pkg / "README.md").exists() else ""
    cff = (pkg / "CITATION.cff").read_text() if (pkg / "CITATION.cff").exists() else ""
    ds = json.loads((pkg / "dataset.json").read_text()) if (pkg / "dataset.json").exists() else {}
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
    sums = pkg / "SHA256SUMS"
    listed = {}
    if sums.exists():
        for line in sums.read_text().splitlines():
            h, _, rel = line.partition("  ")
            listed[rel.removeprefix("./")] = h
    else:
        bad.append("missing SHA256SUMS")
    for rel, h in listed.items():
        p = pkg / rel
        if not p.exists():
            bad.append(f"SHA256SUMS lists {rel}, which is missing")
        elif hashes and sha256(p) != h:
            bad.append(f"{rel}: checksum differs from SHA256SUMS")
    for p in pkg.rglob("*.nii.gz"):
        if str(p.relative_to(pkg)) not in listed:
            bad.append(f"{p.relative_to(pkg)} is not in SHA256SUMS")
    # splits
    if (pkg / "splits.json").exists():
        sp = json.loads((pkg / "splits.json").read_text())
        logs = set(ds.get("logs", []))
        parts = set(ds.get("gold_parts", []))
        have = {p.name for d in ("logs", "gold") if (pkg / d).is_dir() for p in (pkg / d).iterdir()}
        for c in sorted((logs | parts) - have):
            bad.append(f"dataset.json lists {c}, which has no folder")
        for k, v in sp.items():
            if k.startswith("_"):
                continue
            for fold in (v if v and isinstance(v[0], dict) else [{"set": v}]):
                for side in ("train", "test", "set"):
                    for c in fold.get(side, []):
                        if c not in logs | parts:
                            bad.append(f"splits.json {k}: {c} is not in the package")
        stems_p = pkg / "metadata" / "stems.json"
        if stems_p.exists():
            stem = {c: s for s, cs in json.loads(stems_p.read_text())["stems"].items() for c in cs}
            train_stems = {stem[c] for c in sp.get("train", []) if c in stem}
            disclosed = set(DISCLOSED_OVERLAP)
            ids_p = pkg / "metadata" / "log_ids.csv"
            if ids_p.exists():                   # a renumbered package: the disclosed log under its public name
                import csv
                with open(ids_p) as f:
                    disclosed |= {r["log"] for r in csv.DictReader(f) if r["scan_id"] in DISCLOSED_OVERLAP}
            leak = {log_of(c) for c in sp.get("test", []) if stem.get(log_of(c)) in train_stems} - disclosed
            for c in sorted(leak):
                bad.append(f"splits.json official: test log {c} shares stem {stem[c]} with training logs (undisclosed)")
            for f in sp.get("cv_stems", []):
                tr = {stem[c] for c in f["train"] if c in stem}
                te = {stem[c] for c in f["test"] if c in stem}
                if tr & te:
                    bad.append(f"splits.json cv_stems fold {f['fold']}: stems {sorted(tr & te)} on both sides")
        for k in ("cv_stems", "cv_logs"):
            if k in sp:
                tests = [c for f in sp[k] for c in f["test"]]
                if sorted(tests) != sorted(logs):
                    bad.append(f"splits.json {k}: the test folds do not cover every log exactly once")
    # croissant against the README
    if (pkg / "croissant.json").exists():
        cr = json.dumps(json.loads((pkg / "croissant.json").read_text()))
        for num in re.findall(r"\d{1,2},\d{3}|\d+\.\d %", cr):
            if num not in readme:
                bad.append(f"croissant.json says {num!r}, README.md does not")
    # Zenodo set
    if zenodo:
        if not zenodo.is_dir():
            bad.append(f"no Zenodo set at {zenodo}")
        else:
            for p in zenodo.iterdir():
                if p.is_dir():
                    bad.append(f"Zenodo set: folder {p.name}/ (Zenodo keeps flat file names)")
            for d in ("logs", "gold", "provenance", "metadata"):
                if (pkg / d).is_dir() and not any(zenodo.glob(f"{d}*.tar")):
                    bad.append(f"Zenodo set: no tar for {d}/")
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
