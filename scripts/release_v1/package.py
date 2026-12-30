"""Dataset v1.0, item 5: the publishable package (docs/NEXT_PHASE.md, 0.3). Run from the data repo on the cluster.

    python package.py OUT_DIR --release data/release/final_labels_2026-11-20 --version 1.0.0-rc1
           [--masks DIR] [--conventions conventions.csv] [--acquisition acquisition.csv] [--geometry geometry.csv]
           [--baselines baselines.md] [--audit audit.md] [--docs-only] [--zenodo]
           [--benchmark-release data/release/final_labels_2026-12-02] [--changes changes.csv]

OUT_DIR/
  README.md            datasheet (Gebru et al.): motivation, composition, collection, labelling, uses, distribution,
                       maintenance, with the label table, conventions, baselines and the point audit
  LICENSE.md  CITATION.cff  CHANGELOG.md  croissant.json  dataset.json  splits.json  evaluate.py
  conventions.csv  volumes.csv  metadata/acquisition.csv  metadata/geometry.csv
  logs/<log>/ct.nii.gz  labels.nii.gz  convention_mask.nii.gz          the 31 whole logs
  logs/<log>/labels_benchmark.nii.gz                                   with --benchmark-release: the labels the
                                                                       published models were trained on
  gold/<part>/ct.nii.gz  labels.nii.gz  labels_hand.nii.gz             the 21 hand-labelled parts of 5 logs
  provenance/                                                          per-log records of the labelling pipeline
  SHA256SUMS
--zenodo also writes OUT_DIR.zenodo/: the top-level files plus one tar per group (logs CT, logs labels, gold,
provenance): under Zenodo's 100 files and 50 GB per record.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEMS = HERE.parents[1] / "configs" / "stems.json"
LOG_NUMBERS = HERE.parents[1] / "configs" / "log_numbers.json"
# an internal log id, with an optional slash list of more numbers of the same prefix (DUB_16/17/18)
ID_RE = re.compile(r"(?<![A-Za-z0-9])(DUB|dub)_(\d+)((?:/\d+)*)(?!\d)(?!/\d)")
TEXT_SUFFIXES = (".md", ".csv", ".json", ".cff", ".txt", ".py")
NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect galleries", "Ignore (partial scan)"]
GOLD_LOGS = ["dub_1", "dub_11", "dub_3", "dub_37", "dub_5"]
CV_FOLDS = 5
TITLE = "Oak log CT defect segmentation dataset"
REPO_URL = "https://github.com/atOliverParkerMorgan/wood-defect-seg"
# The review in numbers, used by README.md and croissant.json alike (release 2026-12-02; update with a new release)
REVIEW = {"N_DRAWINGS": "1,471", "N_ROUNDS": "ten", "N_RECORDS": "16,621", "RECORDS_HELD": "95.1 %",
          "N_SCANNED": "40", "MEDIAN_DIAMETER": "29 cm"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        dst.hardlink_to(src)                 # same file system: no second copy of 18 GB
    except OSError:
        shutil.copy2(src, dst)


def stem_groups(logs: list, stems: dict) -> list:
    """The logs grouped by the stem they were cut from (configs/stems.json); a log with no known partner is its own group."""
    seen, groups = set(), []
    for name in sorted(stems.get("stems", {})):
        g = [c for c in stems["stems"][name] if c in logs]
        if g:
            groups.append(sorted(g, key=lambda c: int(c.split("_")[1])))
            seen.update(g)
    groups += [[c] for c in sorted(logs, key=lambda c: int(c.split("_")[1])) if c not in seen]
    return groups


def stem_folds(logs: list, stems: dict, k: int = CV_FOLDS) -> list:
    """k folds that never split a stem: largest stems first, each into the fold with the fewest logs (ties: lowest)."""
    folds = [[] for _ in range(k)]
    for g in sorted(stem_groups(logs, stems), key=lambda g: (-len(g), g[0])):
        min(folds, key=len).extend(g)
    key = lambda c: int(c.split("_")[1])
    return [{"fold": i, "test": sorted(f, key=key), "train": sorted((c for c in logs if c not in f), key=key)}
            for i, f in enumerate(folds)]


def splits(logs: list, parts: list, stems: dict | None = None) -> dict:
    from collections import defaultdict

    by = defaultdict(list)
    for p in parts:
        by[p.rsplit("_part", 1)[0]].append(p)
    rng = random.Random(20261121)
    order = sorted(logs, key=lambda c: int(c.split("_")[1]))
    rng.shuffle(order)
    cv = [{"fold": k, "test": sorted(order[k::CV_FOLDS], key=lambda c: int(c.split("_")[1])),
           "train": sorted((c for c in logs if c not in order[k::CV_FOLDS]), key=lambda c: int(c.split("_")[1]))}
          for k in range(CV_FOLDS)]
    return {
        "_doc": "Official: train on the 31 logs, test on the 21 gold parts (5 logs); report per log (parts pooled), "
                "mean over logs, bootstrap over logs (evaluate.py). lolo_gold: hold out one gold log, train on the 31 "
                "logs and the other gold logs. cv_logs: 5 folds over the 31 logs, scored against their own labels "
                "(agreement with the pipeline labels, not hand ground truth). The 31 logs' labels were made with "
                "models trained on the gold logs, so 'official' carries the gold annotators' style into training. "
                "Logs do share trees: metadata/stems.json lists 7 stems holding 18 of the 31 logs (from their end "
                "faces). cv_stems: 5 folds over the 31 logs that never split a stem; use it for cross-validation. "
                "cv_logs is a random 5-fold split kept only to compare with earlier results: it puts logs of one tree "
                "on both sides. The gold log dub_1 (official test) shares stem S6 with the training logs DUB_10 and "
                "DUB_19.",
        "train": sorted(logs, key=lambda c: int(c.split("_")[1])), "test": sorted(parts),
        "lolo_gold": [{"fold": k, "test": sorted(by[g]), "train": sorted(logs, key=lambda c: int(c.split("_")[1])) +
                       sorted(p for h in GOLD_LOGS if h != g for p in by[h])} for k, g in enumerate(sorted(by))],
        "cv_logs": cv,
        **({"cv_stems": stem_folds(logs, stems)} if stems else {}),
    }


def public_ids(path: Path = LOG_NUMBERS) -> dict:
    """Internal log id -> public name (configs/log_numbers.json: the 31 whole logs log_01-log_31, gold logs 32-36)."""
    d = json.loads(Path(path).read_text())
    return {k: d["format"].format(v) for k, v in d["numbers"].items()}


def renumber_text(t: str, ids: dict) -> str:
    """Every internal log id in t by its public name; 'DUB_16/17' -> 'log_13/14'. Ids not in the table stay."""
    def one(m):
        pre, nums = m.group(1), [m.group(2)] + [n for n in m.group(3).split("/") if n]
        new = [ids.get(f"{pre}_{n}") for n in nums]
        if any(v is None for v in new):
            return m.group(0)
        head = new[0]
        stem = head.rsplit("_", 1)[0]
        return "/".join([head] + [v[len(stem) + 1:] if v.startswith(stem + "_") else v for v in new[1:]])
    return ID_RE.sub(one, t)


def renumber(out: Path, ids: dict, stems: dict | None = None) -> None:
    """The package under public log names: folders and file names under logs/, gold/, provenance/, and every id in
    its text files; metadata/log_ids.csv keeps the table (written last, so it holds the internal ids)."""
    for d in ("logs", "gold", "provenance"):
        base = out / d
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*"), key=lambda p: -len(p.parts)):    # deepest first: parents still valid
            n = renumber_text(p.name, ids)
            if n == p.name:
                continue
            dst = p.with_name(n)
            if dst.exists():                         # a rebuild over a renumbered package: the new copy wins
                shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
            p.rename(dst)
    for p in out.rglob("*"):
        if p.is_file() and p.suffix in TEXT_SUFFIXES and p.name != "log_ids.csv":
            t = p.read_text()
            n = renumber_text(t, ids)
            if n != t:                                # a new file, never through a hard link into the release
                tmp = p.with_name(p.name + ".tmp")
                tmp.write_text(n)
                tmp.replace(p)
    stem = {c: s for s, cs in (stems or {}).get("stems", {}).items() for c in cs}
    (out / "metadata").mkdir(exist_ok=True)
    with open(out / "metadata" / "log_ids.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["log", "scan_id", "kind", "stem"])
        for k, v in sorted(ids.items(), key=lambda kv: kv[1]):
            w.writerow([v, k, "gold" if k.startswith("dub_") else "log", stem.get(k, "")])


def read_csv(p):
    if not p or not Path(p).exists():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def volume_rows(rows: list) -> list:
    """volumes.csv rows with the columns name, kind (log, gold) and one per class, from either layout of the releases
    (since 2026-12-18: set, case, '<class> (cm3)')."""
    if not rows or "name" in rows[0]:
        return rows
    return [{"name": r["case"], "kind": {"logs": "log"}.get(r["set"], r["set"]),
             **{k.removesuffix(" (cm3)"): v for k, v in r.items() if k not in ("set", "case")}} for r in rows]


def fill(template: str, values: dict) -> str:
    for k, v in values.items():
        template = template.replace("{" + k + "}", str(v))
    return template


def volumes_table(rows: list) -> str:
    cls = NAMES[1:7]
    out = ["| set | items | " + " | ".join(cls) + " |", "|---|---:|" + "---:|" * len(cls)]
    for kind, label in (("log", "31 logs"), ("gold", "21 gold parts")):
        R = [r for r in rows if r["kind"] == kind]
        if not R:
            continue
        tot = {c: sum(float(r.get(c) or r.get(c.replace("Insect galleries", "Insect damage")) or 0) for r in R) for c in cls}
        mat = sum(tot.values())
        out.append(f"| {label} | {len(R)} | " + " | ".join(f"{tot[c] / 1000:,.2f} L ({100 * tot[c] / mat:.2f} %)" for c in cls) + " |")
    return "\n".join(out)


def croissant(out: Path, version: str, files: list, logs: list, parts: list, doi: str = "", date: str = "") -> dict:
    """Croissant 1.0 metadata with the Responsible-AI fields (NeurIPS Evaluations & Datasets asks for both)."""
    ctx = {"@language": "en", "@vocab": "https://schema.org/", "citeAs": "cr:citeAs", "column": "cr:column",
           "conformsTo": "dct:conformsTo", "cr": "http://mlcommons.org/croissant/", "rai": "http://mlcommons.org/croissant/RAI/",
           "data": {"@id": "cr:data", "@type": "@json"}, "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
           "dct": "http://purl.org/dc/terms/", "examples": {"@id": "cr:examples", "@type": "@json"},
           "extract": "cr:extract", "field": "cr:field", "fileProperty": "cr:fileProperty", "fileObject": "cr:fileObject",
           "fileSet": "cr:fileSet", "format": "cr:format", "includes": "cr:includes", "isLiveDataset": "cr:isLiveDataset",
           "jsonPath": "cr:jsonPath", "key": "cr:key", "md5": "cr:md5", "parentField": "cr:parentField", "path": "cr:path",
           "recordSet": "cr:recordSet", "references": "cr:references", "regex": "cr:regex", "repeated": "cr:repeated",
           "replace": "cr:replace", "samplingRate": "cr:samplingRate", "equivalentProperty": "cr:equivalentProperty", "sc": "https://schema.org/", "separator": "cr:separator", "source": "cr:source",
           "subField": "cr:subField", "transform": "cr:transform"}
    dist = [{"@type": "cr:FileObject", "@id": "volumes.csv-file" if f["name"] == "volumes.csv" else f["name"],
             "name": f["name"], "contentUrl": f["name"], "encodingFormat": f["format"], "sha256": f["sha256"],
             "contentSize": f"{f['bytes']} B"} for f in files]
    vol_fields = [{"@type": "cr:Field", "@id": f"volumes/{n.replace(' ', '_').replace('(', '').replace(')', '')}",
                   "name": n, "dataType": "sc:Float" if i else "sc:Text",
                   "source": {"fileObject": {"@id": "volumes.csv-file"}, "extract": {"column": n}}}
                  for i, n in enumerate(["name"] + NAMES)]
    return {
        "@context": ctx, "@type": "sc:Dataset", "name": TITLE, "conformsTo": ["http://mlcommons.org/croissant/1.0",
                                                                             "http://mlcommons.org/croissant/RAI/1.0"],
        "description": "X-ray CT volumes of 36 European oak (Quercus) log sections with voxel labels in 7 classes "
                       "(healthy wood, knot, rot, bark, crack, insect galleries, background): 31 whole logs labelled by a "
                       "documented semi-automatic pipeline with the author's review, and 21 hand-labelled parts of 5 logs "
                       "as the test set.",
        "version": version, "license": "https://creativecommons.org/licenses/by/4.0/",
        "keywords": ["computed tomography", "wood", "oak", "defects", "knots", "segmentation", "3D", "benchmark"],
        "creator": {"@type": "sc:Person", "name": "Oliver Parker Morgan"},
        "citeAs": "Morgan, O. P. Oak log CT defect segmentation dataset, version " + version + "." +
                  (f" https://doi.org/{doi}" if doi else ""),
        "isLiveDataset": False, "distribution": dist,
        **({"url": f"https://doi.org/{doi}", "sameAs": REPO_URL, "identifier": doi} if doi else {"url": REPO_URL}),
        **({"datePublished": date} if date else {}),
        "recordSet": [{"@type": "cr:RecordSet", "@id": "volumes", "name": "volumes",
                       "description": "Class volumes per log and gold part (cm3).", "field": vol_fields}],
        "rai:dataCollection": f"{REVIEW['N_SCANNED']} oak log sections scanned on one Siemens SOMATOM Scope medical CT "
                              "(130 kV, B60s kernel, 0.75 mm slices, 28-29 June 2022); 36 scans usable (31 whole logs, "
                              f"5 hand-labelled logs); sections 0.46-0.72 m long, median diameter {REVIEW['MEDIAN_DIAMETER']}.",
        "rai:dataCollectionType": ["Manual Human Curated", "Machine generated"],
        "rai:dataAnnotationProtocol": "Gold: 5 logs annotated in CVAT by two annotators, each reviewing the other. Logs: "
                                      "two nnU-Net models vote, CT-physics rules fix each class (bark layer, crack redraw, "
                                      f"voids, rot vs crack), then the author's {REVIEW['N_DRAWINGS']} sparse drawings over "
                                      f"{REVIEW['N_ROUNDS']} review rounds "
                                      "are read against the CT; a last pass of corrections was made and checked with AI "
                                      "review sessions (LABELLING.md); conventions in README.md and conventions.csv.",
        "rai:dataAnnotationPlatform": ["CVAT", "a web review page with drawing tools (claude.ai artifact)"],
        "rai:machineAnnotationTools": ["nnU-Net v2 ResEnc-L (Dataset002 and Dataset011 e02_baseline)",
                                       "wood-defect-seg labelling rules (git commit in provenance)"],
        "rai:annotationsPerItem": "gold: one annotation, cross-reviewed; logs: one pipeline output plus the author's review",
        "rai:dataAnnotationAnalysis": "Pipeline without human input against the gold: mean Dice 0.79-0.83; pins held "
                                      f"{REVIEW['RECORDS_HELD']} of {REVIEW['N_RECORDS']} records; blind point audit of the labels in "
                                      "README.md.",
        "rai:dataLimitations": "One species, one site, one scanner, stored logs; short sections, not sawlogs; some "
                               "conventions are per log (inner bark, the bark/wood seam: convention masks); test set of "
                               "5 logs gives wide intervals; the logs' labels carry the gold annotators' style.",
        "rai:dataBiases": "Defect frequencies reflect one stand and storage history; insect galleries at the cambium "
                          "were marked by the reviewer but not by the hand annotators.",
        "rai:personalSensitiveInformation": "None: the volumes show wood; DICOM tags that could name people are not "
                                            "included.",
        "rai:dataUseCases": "Training and benchmarking 3-D segmentation of internal wood defects; studies of what CT "
                            "resolution is needed per defect class; defect statistics of oak.",
        "rai:dataReleaseMaintenancePlan": "Versioned releases (semantic versions; v1.x corrections listed in "
                                          f"CHANGELOG.md); issues on {REPO_URL}.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--version", default="1.0.0-rc1")
    ap.add_argument("--hand-dir", type=Path, default=Path("data/raw/labels"))
    ap.add_argument("--gold-dir", type=Path, help="the gold labels (default: the release's gold/)")
    ap.add_argument("--masks", type=Path)
    ap.add_argument("--conventions", type=Path)
    ap.add_argument("--acquisition", type=Path)
    ap.add_argument("--geometry", type=Path)
    ap.add_argument("--baselines", type=Path)
    ap.add_argument("--audit", type=Path)
    ap.add_argument("--code-commit", default="")
    ap.add_argument("--doi", default="", help="the Zenodo DOI (reserve it before the upload): README, CITATION, Croissant")
    ap.add_argument("--date", default="", help="the publication date, YYYY-MM-DD")
    ap.add_argument("--docs-only", action="store_true", help="rewrite the documents and checksums, keep the volumes")
    ap.add_argument("--zenodo", action="store_true")
    ap.add_argument("--benchmark-release", type=Path, help="an earlier label release whose logs/ the published models "
                    "were trained on: shipped as logs/<log>/labels_benchmark.nii.gz, with its provenance and README")
    ap.add_argument("--changes", type=Path, help="cm3 moved per log and class pair, benchmark labels to labels")
    ap.add_argument("--keep-ids", action="store_true", help="keep the internal log ids (DUB_n, dub_n), no log_NN")
    a = ap.parse_args()
    out = a.out
    rel = a.release
    bench = a.benchmark_release
    logs = sorted((p.name[:-7] for p in (rel / "logs").glob("*.nii.gz")), key=lambda c: int(c.split("_")[1]))
    gold_dir = a.gold_dir or (rel / "gold")
    parts = sorted(p.name[:-7] for p in gold_dir.glob("*.nii.gz"))
    out.mkdir(parents=True, exist_ok=True)
    if not a.docs_only:
        for c in logs:
            meta = json.loads((Path("data/annotation/cases") / c / "meta.json").read_text())
            link_or_copy(Path(meta["ct"]), out / "logs" / c / "ct.nii.gz")
            link_or_copy(rel / "logs" / f"{c}.nii.gz", out / "logs" / c / "labels.nii.gz")
            if bench:
                link_or_copy(bench / "logs" / f"{c}.nii.gz", out / "logs" / c / "labels_benchmark.nii.gz")
            if a.masks and (a.masks / f"{c}.nii.gz").exists():
                link_or_copy(a.masks / f"{c}.nii.gz", out / "logs" / c / "convention_mask.nii.gz")
        for p in parts:
            link_or_copy(Path("data/raw/images") / f"{p}_0000.nii.gz", out / "gold" / p / "ct.nii.gz")
            link_or_copy(gold_dir / f"{p}.nii.gz", out / "gold" / p / "labels.nii.gz")
            if (a.hand_dir / f"{p}.nii.gz").exists():
                link_or_copy(a.hand_dir / f"{p}.nii.gz", out / "gold" / p / "labels_hand.nii.gz")
        prov = next((r / "provenance" for r in (rel, bench) if r and (r / "provenance").exists()), None)
        if prov:
            shutil.copytree(prov, out / "provenance", dirs_exist_ok=True)
        print(f"volumes: {len(logs)} logs, {len(parts)} gold parts", flush=True)
    # tables and documents
    (out / "metadata").mkdir(exist_ok=True)
    for src, dst in ((a.conventions, out / "conventions.csv"), (a.acquisition, out / "metadata" / "acquisition.csv"),
                     (a.geometry, out / "metadata" / "geometry.csv"), (a.changes, out / "changes.csv")):
        if src and Path(src).exists():
            shutil.copy2(src, dst)
    if bench:                                    # the corrections first, then the conventions of the benchmark release
        (out / "LABELLING.md").write_text((HERE / "LABELLING_corrections.md").read_text().rstrip() + "\n\n---\n\n" +
                                          (bench / "README.md").read_text())
    elif (rel / "README.md").exists():
        shutil.copy2(rel / "README.md", out / "LABELLING.md")
    vol_rows = volume_rows(read_csv(rel / "volumes.csv"))
    with open(out / "volumes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "kind"] + NAMES)
        w.writeheader()
        for r in vol_rows:
            w.writerow({"name": r["name"], "kind": r["kind"],
                        **{n: r.get(n, r.get(n.replace("Insect galleries", "Insect damage"), "")) for n in NAMES}})
    stems = json.loads(STEMS.read_text()) if STEMS.exists() else None
    if stems:
        shutil.copy2(STEMS, out / "metadata" / "stems.json")
    (out / "splits.json").write_text(json.dumps(splits(logs, parts, stems), indent=1))
    shutil.copy2(HERE / "evaluate.py", out / "evaluate.py")
    dataset = {"name": TITLE, "version": a.version, "labels": {str(i): n for i, n in enumerate(NAMES)},
               "label_priority": "insect > crack > rot > bark > knot > background > healthy wood",
               "convention_mask_bits": {"1": "inner-bark band (bark within the log's deeper offset of the wood)",
                                        "2": "the air seam between attached bark and the wood, labelled per log"},
               "logs": logs, "gold_parts": parts, "gold_logs": GOLD_LOGS, "source_release": rel.name,
               "gold_labels": gold_dir.name if a.gold_dir else f"{rel.name}/gold",
               "code_commit": a.code_commit,
               **({"benchmark_labels": {"file": "logs/<log>/labels_benchmark.nii.gz", "source_release": bench.name}}
                  if bench else {}),
               "renamed": {"Insect damage": "Insect galleries (label 6; same voxels, the class holds galleries and holes)"}}
    (out / "dataset.json").write_text(json.dumps(dataset, indent=1))
    geo = read_csv(a.geometry)
    lengths = [float(r["length_m"]) for r in geo if r.get("length_m")]
    vals = {"VERSION": a.version, "RELEASE": rel.name, "CODE_COMMIT": a.code_commit or "(see provenance)",
            **REVIEW, "REPO_URL": REPO_URL, "BENCH_RELEASE": bench.name if bench else rel.name,
            "DOI_LINE": f"DOI: [{a.doi}](https://doi.org/{a.doi}). " if a.doi else "",
            "CFF_EXTRA": "".join([f'doi: "{a.doi}"\n' if a.doi else "", f'date-released: "{a.date}"\n' if a.date else ""]),
            "N_LOGS": len(logs), "N_PARTS": len(parts), "VOLUMES_TABLE": volumes_table(vol_rows),
            "LENGTHS": (f"{min(lengths):.2f}-{max(lengths):.2f} m (median {sorted(lengths)[len(lengths) // 2]:.2f} m, "
                        f"{sum(lengths):.1f} m in total)") if lengths else "0.49-0.72 m",
            "BASELINES": Path(a.baselines).read_text() if a.baselines and Path(a.baselines).exists() else
            "_Scores of the baseline models are added when the benchmark runs finish (scripts/release_v1/README)._",
            "AUDIT": Path(a.audit).read_text() if a.audit and Path(a.audit).exists() else
            "_The blind point audit (about 720 voxels, CT only, named by the author) is in progress; its per-class "
            "results go here._"}
    (out / "README.md").write_text(fill((HERE / "README_v1.md").read_text(), vals))
    for name in ("LICENSE.md", "CITATION.cff", "CHANGELOG.md"):
        (out / name).write_text(fill((HERE / name).read_text(), vals))
    if not a.keep_ids:
        ids = public_ids()
        renumber(out, ids, stems)
        logs, parts = [renumber_text(c, ids) for c in logs], [renumber_text(p, ids) for p in parts]
    # checksums, archives, Croissant
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name not in ("SHA256SUMS", "croissant.json"))
    sums = {p: sha256(p) for p in files}
    (out / "SHA256SUMS").write_text("".join(f"{h}  {p.relative_to(out)}\n" for p, h in sums.items()))
    listing = []
    if a.zenodo:
        z = out.parent / (out.name + ".zenodo")
        z.mkdir(exist_ok=True)
        groups = {"logs_ct.tar": [p for p in files if p.relative_to(out).parts[0] == "logs" and p.name == "ct.nii.gz"],
                  "logs_labels.tar": [p for p in files if p.relative_to(out).parts[0] == "logs" and p.name != "ct.nii.gz"],
                  "gold.tar": [p for p in files if p.relative_to(out).parts[0] == "gold"],
                  "provenance.tar": [p for p in files if p.relative_to(out).parts[0] == "provenance"],
                  # Zenodo keeps flat file names, so metadata/ travels as a tar that unpacks into the package layout
                  "metadata.tar": [p for p in files if p.relative_to(out).parts[0] == "metadata"]}
        for name, members in groups.items():
            if not members:
                continue
            if a.docs_only and (z / name).exists():     # the volumes did not change: keep the archive
                listing.append(z / name)
                continue
            with tarfile.open(z / name, "w") as t:
                for p in members:
                    t.add(p, arcname=str(p.relative_to(out)))
            listing.append(z / name)
        for p in files:
            if len(p.relative_to(out).parts) == 1:
                dst = z / p.relative_to(out)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
                listing.append(dst)
        shutil.copy2(out / "SHA256SUMS", z / "SHA256SUMS")
        base = z
        fobjs = [{"name": str(p.relative_to(base)), "sha256": sha256(p), "bytes": p.stat().st_size,
                  "format": "application/x-tar" if p.suffix == ".tar" else "text/csv" if p.suffix == ".csv" else
                  "application/json" if p.suffix == ".json" else "text/markdown" if p.suffix == ".md" else "text/plain"}
                 for p in listing]
        cr = croissant(z, a.version, fobjs, logs, parts, a.doi, a.date)
        (z / "croissant.json").write_text(json.dumps(cr, indent=1))
        print(f"zenodo: {len(list(z.rglob('*')))} files, {sum(p.stat().st_size for p in z.rglob('*') if p.is_file()) / 1e9:.1f} GB -> {z}")
    fobjs = [{"name": str(p.relative_to(out)), "sha256": sums[p], "bytes": p.stat().st_size,
              "format": "application/gzip" if p.name.endswith(".gz") else "text/csv" if p.suffix == ".csv" else
              "application/json" if p.suffix == ".json" else "text/markdown" if p.suffix == ".md" else "text/plain"}
             for p in files if len(p.relative_to(out).parts) == 1]
    (out / "croissant.json").write_text(json.dumps(croissant(out, a.version, fobjs, logs, parts, a.doi, a.date), indent=1))
    print(f"package: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e9:.1f} GB -> {out}")


if __name__ == "__main__":
    main()
