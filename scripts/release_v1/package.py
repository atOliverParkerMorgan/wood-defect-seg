"""Dataset v1.0, item 5: the publishable package (docs/NEXT_PHASE.md, 0.3). Run from the data repo on the cluster.

    python package.py OUT_DIR --release data/release/final_labels_2026-12-24 --version 1.0.0
           [--masks DIR] [--conventions conventions.csv] [--acquisition acquisition.csv] [--geometry geometry.csv]
           [--test-geometry geometry_test.csv] [--baselines baselines.md] [--audit audit.md] [--overview overview.jpg]
           [--docs-only] [--zenodo]
           [--benchmark-release data/release/final_labels_2026-12-02] [--changes changes.csv]

OUT_DIR/
  README.md  LICENSE.md  CITATION.cff  CHANGELOG.md  SHA256SUMS.txt
  train/<log>/   ct.nii.gz  labels.nii.gz  convention_mask.nii.gz                the 31 whole logs
                 labels_benchmark.nii.gz      with --benchmark-release: the labels the published models learned from
  test/<part>/   ct.nii.gz  labels.nii.gz  labels_hand.nii.gz             the 21 hand-labelled parts of 5 logs
  docs/          DATASHEET.md (Gebru et al.)  LABELLING.md  BENCHMARK.md  overview.jpg
  tables/        README.md  overview.csv  class_volumes.csv  conventions.csv  label_changes.csv  scan_settings.csv
                 stems.json
  benchmark/     splits.json  evaluate.py  dataset.json
  viewer/        view_log.py  colours for 3D Slicer and ITK-SNAP
  labelling_records/   README.md  train/<log>/*.json  test/*.json  history_<benchmark release>.md
--zenodo also writes OUT_DIR.zenodo/, a flat folder (Zenodo keeps no folders): numbered zips that all unpack into one
oak-ct-defects/ folder, the README, the overview picture and croissant.json. Every zip stays under 4 GB, so that old
unzip programs can open it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEMS = HERE.parents[1] / "configs" / "stems.json"
LOG_NUMBERS = HERE.parents[1] / "configs" / "log_numbers.json"
# an internal log id, with an optional slash list of more numbers of the same prefix (DUB_16/17/18)
ID_RE = re.compile(r"(?<![A-Za-z0-9])(DUB|dub)_(\d+)((?:/\d+)*)(?!\d)(?!/\d)")
TEXT_SUFFIXES = (".md", ".csv", ".json", ".cff", ".txt", ".py")
NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect galleries", "Ignore (partial scan)"]
FOLDERS = ("train", "test", "docs", "tables", "benchmark", "viewer", "labelling_records")
TOP = "oak-ct-defects"                  # the folder every zip unpacks into
SAMPLE = ("DUB_10", "dub_3_part0")      # a small whole log and the one-part test log, for the sample zip
ZIP_LIMIT = 4_200_000_000               # bytes per zip: below 4 GiB, which old unzip programs need
GOLD_LOGS = ["dub_1", "dub_11", "dub_3", "dub_37", "dub_5"]
CV_FOLDS = 5
TITLE = "Oak log CT defect segmentation dataset"
REPO_URL = "https://github.com/atOliverParkerMorgan/wood-defect-seg"
# The review in numbers, used by README.md and croissant.json alike (release 2026-12-02; update with a new release)
REVIEW = {"N_DRAWINGS": "1,471", "N_AUTHOR_DRAWINGS": "1,464", "N_ROUNDS": "ten", "N_RECORDS": "16,621", "RECORDS_HELD": "95.1 %",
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
        "_doc": "train and test: the official split, 31 training logs and 21 hand-labelled parts of 5 test logs. Report "
                "per log (parts pooled), then the mean over logs (evaluate.py). lolo_test: hold out one test log, train on "
                "the 31 logs and the other test logs. cv_stems: 5 folds over the 31 training logs that never split a tree; "
                "use these for cross-validation. cv_logs: random folds kept only to compare with earlier results; they put "
                "logs of one tree on both sides. In cv_stems and cv_logs a log is scored against its own labels, so the "
                "score is agreement with the labelling pipeline, not with hand labels. 7 trees hold 18 of the 31 training "
                "logs (tables/stems.json). The test log dub_1 shares tree S6 with the training logs DUB_10 and DUB_19. The "
                "training labels were made with models trained on the test logs, so they carry the annotators' style.",
        "train": sorted(logs, key=lambda c: int(c.split("_")[1])), "test": sorted(parts),
        "lolo_test": [{"fold": k, "test": sorted(by[g]), "train": sorted(logs, key=lambda c: int(c.split("_")[1])) +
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


def renumber(out: Path, ids: dict) -> None:
    """The package under public log names: folders and file names under train/, test/ and labelling_records/, and every
    id in its text files. The scan names survive only in tables/overview.csv, which is written after this step."""
    for d in ("train", "test", "labelling_records"):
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
        if p.is_file() and p.suffix in TEXT_SUFFIXES and p.name != "overview.csv":
            t = p.read_text()
            n = renumber_text(t, ids)
            if n != t:                                # a new file, never through a hard link into the release
                tmp = p.with_name(p.name + ".tmp")
                tmp.write_text(n)
                tmp.replace(p)
    for p in sorted((out / "tables").glob("*.csv")):  # the rows came in the order of the scan names (DUB_10 before DUB_2)
        rows = read_csv(p)
        if rows:
            tmp = p.with_name(p.name + ".tmp")
            write_csv(tmp, sorted(rows, key=lambda r: next(iter(r.values()))))
            tmp.replace(p)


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


def write_csv(p: Path, rows: list, fields: list | None = None) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def log_of(case: str) -> str:
    return re.sub(r"_part\d+$", "", case)


def slug(cls: str) -> str:
    """'Healthy wood' -> 'healthy_wood_cm3', a column name of class_volumes.csv."""
    return cls.split(" (")[0].lower().replace(" ", "_") + "_cm3"


def overview_rows(geometry: list, ids: dict, stems: dict | None) -> list:
    """tables/overview.csv: one row per folder of train/ and test/, from the rows of metadata.py geometry (labels of
    whole logs and of test parts). ids: internal log id -> public name ({} keeps the internal ids)."""
    stem = {c: s for s, cs in (stems or {}).get("stems", {}).items() for c in cs}
    out = []
    for r in geometry:
        case, scan = r["log"], log_of(r["log"])
        n, mm = r["shape"].split("x"), r["spacing_mm"].split("x")
        if str(r["log_axis"]) != "2":
            raise SystemExit(f"{case}: the log runs along axis {r['log_axis']}, tables/README.md promises axis 2")
        out.append({"case": renumber_text(case, ids), "log": renumber_text(scan, ids),
                    "set": "test" if scan in GOLD_LOGS else "train", "scan_name": scan, "stem": stem.get(scan, ""),
                    "voxels_x": n[0], "voxels_y": n[1], "voxels_z": n[2],
                    "voxel_x_mm": mm[0], "voxel_y_mm": mm[1], "voxel_z_mm": mm[2],
                    "length_m": r["length_m"], "scored_length_m": r["scored_length_m"],
                    "diameter_mm": r["diameter_median_mm"], "diameter_min_mm": r["diameter_min_mm"],
                    "diameter_max_mm": r["diameter_max_mm"], "wood_and_bark_litres": r["material_litres"]})
    return sorted(out, key=lambda r: (r["set"] != "train", [int(x) for x in re.findall(r"\d+", r["case"])]))


def class_volume_rows(rows: list) -> list:
    """tables/class_volumes.csv from the release's volumes (volume_rows)."""
    return [{"case": r["name"], "set": "test" if r["kind"] == "gold" else "train",
             **{slug(n): r.get(n, r.get(n.replace("Insect galleries", "Insect damage"), "")) for n in NAMES}} for r in rows]


def scan_setting_rows(rows: list, logs: list) -> list:
    """The DICOM table for the logs of this package, without the columns that are empty for all of them."""
    rows = [r for r in rows if r["log"] in logs]
    keep = [k for k in (rows[0] if rows else {}) if any((r.get(k) or "").strip() for r in rows)]
    return [{k: r[k] for k in keep} for r in rows]


CONVENTION_COLUMNS = {"family": "bark_type", "author_pins": "author_drawings", "claude_pins": "assistant_drawings"}


def convention_rows(rows: list) -> list:
    """conventions.csv with the column names that tables/README.md explains and the package's class names."""
    return [{CONVENTION_COLUMNS.get(k, k): "Insect galleries" if v == "Insect damage" else v for k, v in r.items()}
            for r in rows]


def change_rows(rows: list) -> list:
    """changes.csv (log, from (...), to (...), cm3) with one plain header line."""
    out = []
    for r in rows:
        log, a, b, v = list(r.values())[:4]
        name = lambda c: "Insect galleries" if c in ("Insect", "Insect damage") else c  # noqa: E731
        out.append({"log": log, "class_in_labels_benchmark": name(a), "class_in_labels": name(b), "volume_cm3": v})
    return out


def human(n: float) -> str:
    """A download size for the README: 390 MB, 15 GB, 4.1 GB."""
    if n < 1e6:
        return f"{max(1, round(n / 1e3))} KB"
    if n < 9.95e8:
        return f"{round(n / 1e6)} MB"
    return f"{n / 1e9:.0f} GB" if n >= 9.95e9 else f"{n / 1e9:.1f} GB"


def make_zip(dst, files: list, root: Path, date: str = "") -> None:
    """files (under root) as oak-ct-defects/<path> in one zip. Fixed times and modes, so the same content gives the same
    bytes and an upload can skip it by its checksum. Volumes and pictures are compressed already and are only stored."""
    day = tuple(int(x) for x in date.split("-")) if date else (1980, 1, 1)
    with zipfile.ZipFile(dst, "w") as z:
        for p in sorted(files):
            info = zipfile.ZipInfo(f"{TOP}/{p.relative_to(root).as_posix()}", day + (0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED if p.suffix in (".gz", ".jpg") else zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            info.file_size = p.stat().st_size
            with open(p, "rb") as src, z.open(info, "w") as out:
                shutil.copyfileobj(src, out, 1 << 22)


def zip_size(files: list, root: Path) -> int:
    """The size of a zip of small files, for the README's download table."""
    buf = io.BytesIO()
    make_zip(buf, files, root)
    return buf.getbuffer().nbytes


def zenodo_zips(out: Path, sample: tuple) -> dict:
    """Zip name -> files of the package OUT. Together zips 2-6 hold every file once; zip 1 repeats a few of them."""
    files = sorted(p for p in out.rglob("*") if p.is_file())
    top = lambda p: p.relative_to(out).parts[0]  # noqa: E731
    size = lambda ps: sum(p.stat().st_size for p in ps)  # noqa: E731
    root = [p for p in files if p.parent == out]
    z = {"1_sample_one_log.zip": [p for p in files if p.parent in (out / "train" / sample[0], out / "test" / sample[1])
                                  or top(p) == "viewer" or p.name in ("LICENSE.md", "CITATION.cff") or p == out / "README.md"],
         "2_docs_tables_tools.zip": root + [p for p in files if top(p) in ("docs", "tables", "benchmark", "viewer")],
         "3_test_set.zip": [p for p in files if top(p) == "test"],
         "4_training_labels.zip": [p for p in files if top(p) == "train" and p.name != "ct.nii.gz"]}
    groups: list = [[]]
    for p in (p for p in files if top(p) == "train" and p.name == "ct.nii.gz"):       # in log order, full zips first
        if groups[-1] and size(groups[-1]) + p.stat().st_size > ZIP_LIMIT:
            groups.append([])
        groups[-1].append(p)
    for g in groups:
        ends = [p.parent.name.rsplit("_", 1)[1] for p in (g[0], g[-1])] if g else ["none", "none"]
        z[f"5_training_ct_logs_{ends[0]}-{ends[1]}.zip"] = g
    z["6_labelling_records.zip"] = [p for p in files if top(p) == "labelling_records"]
    return {k: v for k, v in z.items() if v}


ZIP_ABOUT = {"1_sample": "One training log and one test part, with the viewer.",
             "2_docs": "Documents, tables, the splits, the scoring script and the viewer.",
             "3_test": "The test set: CT, labels and hand labels of 21 parts of 5 logs.",
             "4_train": "The labels of the 31 training logs.",
             "5_train": "The CT scans of the training logs named in the file name.",
             "6_label": "What each labelling step did to each log."}


def fill(template: str, values: dict) -> str:
    for k, v in values.items():
        template = template.replace("{" + k + "}", str(v))
    return template


def volumes_table(rows: list) -> str:
    cls = NAMES[1:7]
    out = ["| volume of each class | folders | " + " | ".join(cls) + " |", "|---|---:|" + "---:|" * len(cls)]
    for kind, label in (("log", "train"), ("gold", "test")):
        R = [r for r in rows if r["kind"] == kind]
        if not R:
            continue
        tot = {c: sum(float(r.get(c) or r.get(c.replace("Insect galleries", "Insect damage")) or 0) for r in R) for c in cls}
        mat = sum(tot.values())
        out.append(f"| {label} | {len(R)} | " + " | ".join(f"{tot[c] / 1000:,.2f} L ({100 * tot[c] / mat:.2f} %)" for c in cls) + " |")
    return "\n".join(out)


def croissant(version: str, files: list, table: dict, doi: str = "", date: str = "") -> dict:
    """Croissant 1.0 metadata of the Zenodo record, with the Responsible-AI fields (NeurIPS Evaluations & Datasets asks
    for both). files: name, sha256, bytes, format and about of each file of the record; table: sha256 and bytes of
    tables/class_volumes.csv, which lies in the zip of the documents."""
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
    base = f"https://zenodo.org/records/{doi.rsplit('.', 1)[1]}/files/" if "/zenodo." in doi else ""
    dist = [{"@type": "cr:FileObject", "@id": f["name"], "name": f["name"], "description": f["about"],
             "contentUrl": f"{base}{f['name']}?download=1" if base else f["name"], "encodingFormat": f["format"],
             "sha256": f["sha256"], "contentSize": f"{f['bytes']} B"} for f in files]
    zips = [f["name"] for f in files if f["name"].endswith(".zip")]
    inside = lambda *start: [{"@id": n} for n in zips if n.startswith(start)]  # noqa: E731
    dist.append({"@type": "cr:FileObject", "@id": "class_volumes.csv", "name": "class_volumes.csv",
                 "description": "Volume of each class per folder, in cm3.", "containedIn": inside("2_")[0],
                 "contentUrl": f"{TOP}/tables/class_volumes.csv", "encodingFormat": "text/csv", "sha256": table["sha256"],
                 "contentSize": f"{table['bytes']} B"})
    for key, about, src, pattern in (
            ("train_ct", "CT scans of the training logs", inside("5_"), "train/*/ct.nii.gz"),
            ("train_labels", "Labels of the training logs", inside("4_"), "train/*/labels.nii.gz"),
            ("test_ct", "CT scans of the test parts", inside("3_"), "test/*/ct.nii.gz"),
            ("test_labels", "Labels of the test parts", inside("3_"), "test/*/labels.nii.gz")):
        dist.append({"@type": "cr:FileSet", "@id": key, "name": key, "description": about + ".",
                     "containedIn": src if len(src) > 1 else src[0], "encodingFormat": "application/gzip",
                     "includes": f"{TOP}/{pattern}"})
    vol_fields = [{"@type": "cr:Field", "@id": f"class_volumes/{c}", "name": c, "description": about, "dataType": kind,
                   "source": {"fileObject": {"@id": "class_volumes.csv"}, "extract": {"column": c}}}
                  for c, about, kind in [("case", "The folder in train/ or test/.", "sc:Text"), ("set", "train or test.", "sc:Text")]
                  + [(slug(n), f"Volume of {n} in cm3.", "sc:Float") for n in NAMES]]
    return {
        "@context": ctx, "@type": "sc:Dataset", "name": TITLE, "conformsTo": ["http://mlcommons.org/croissant/1.0",
                                                                             "http://mlcommons.org/croissant/RAI/1.0"],
        "description": "X-ray CT volumes of 36 European oak (Quercus) log sections with voxel labels in 7 classes "
                       "(healthy wood, knot, rot, bark, crack, insect galleries, background): 31 whole logs labelled by a "
                       "documented semi-automatic pipeline with the author's review (train), and 21 hand-labelled parts of "
                       "5 logs (test).",
        "version": version, "license": "https://creativecommons.org/licenses/by/4.0/",
        "keywords": ["computed tomography", "wood", "oak", "defects", "knots", "segmentation", "3D", "benchmark"],
        "creator": {"@type": "sc:Person", "name": "Oliver Parker Morgan"},
        "citeAs": "Morgan, O. P. Oak log CT defect segmentation dataset, version " + version + "." +
                  (f" https://doi.org/{doi}" if doi else ""),
        "isLiveDataset": False, "distribution": dist,
        **({"url": f"https://doi.org/{doi}", "sameAs": REPO_URL, "identifier": doi} if doi else {"url": REPO_URL}),
        **({"datePublished": date} if date else {}),
        "recordSet": [{"@type": "cr:RecordSet", "@id": "class_volumes", "name": "class_volumes",
                       "description": "Class volumes per training log and test part (cm3).", "field": vol_fields}],
        "rai:dataCollection": f"{REVIEW['N_SCANNED']} oak log sections scanned on one Siemens SOMATOM Scope medical CT "
                              "(130 kV, B60s kernel, 0.75 mm slices, 28-29 June 2022); 36 scans usable (31 whole logs, "
                              f"5 hand-labelled logs); sections 0.46-0.72 m long, median diameter {REVIEW['MEDIAN_DIAMETER']}.",
        "rai:dataCollectionType": ["Manual Human Curated", "Machine generated"],
        "rai:dataAnnotationProtocol": "Test: 5 logs annotated in CVAT by two annotators, one of whom reviewed all. Train: "
                                      "two nnU-Net models vote, CT-physics rules fix each class (bark layer, crack redraw, "
                                      f"voids, rot vs crack), then the author's {REVIEW['N_AUTHOR_DRAWINGS']} sparse drawings over "
                                      f"{REVIEW['N_ROUNDS']} review rounds "
                                      "are read against the CT; a last pass of corrections was made and checked with AI "
                                      "review sessions (docs/LABELLING.md, tables/conventions.csv).",
        "rai:dataAnnotationPlatform": ["CVAT", "a web review page with drawing tools (claude.ai artifact)"],
        "rai:machineAnnotationTools": ["SAM 3 in CVAT (outlines proposed on the test logs)",
                                       "nnU-Net v2 ResEnc-L (Dataset002 and Dataset011 e02_baseline)",
                                       "wood-defect-seg labelling rules (code commit in docs/DATASHEET.md)"],
        "rai:annotationsPerItem": "test: one annotation, cross-reviewed; train: one pipeline output plus the author's review",
        "rai:dataAnnotationAnalysis": "Pipeline without human input against the test labels: mean Dice 0.79-0.83; drawings held "
                                      f"{REVIEW['RECORDS_HELD']} of {REVIEW['N_RECORDS']} records; blind point audit of the labels in "
                                      "docs/DATASHEET.md.",
        "rai:dataLimitations": "One species, one site, one scanner, stored logs; short sections, not sawlogs; some "
                               "conventions are per log (inner bark, the bark/wood seam: convention masks); test set of "
                               "5 logs gives wide intervals; the training labels carry the hand annotators' style.",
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
    ap.add_argument("--benchmark-release", type=Path, required=True, help="the label release whose logs/ the published "
                    "models were trained on: shipped as train/<log>/labels_benchmark.nii.gz, with its records and README")
    ap.add_argument("--version", default="1.0.0-rc1")
    ap.add_argument("--hand-dir", type=Path, default=Path("data/raw/labels"))
    ap.add_argument("--gold-dir", type=Path, help="the test labels (default: the release's gold/)")
    ap.add_argument("--masks", type=Path)
    ap.add_argument("--conventions", type=Path)
    ap.add_argument("--acquisition", type=Path)
    ap.add_argument("--geometry", type=Path, help="metadata.py geometry of the 31 logs")
    ap.add_argument("--test-geometry", type=Path, help="metadata.py geometry --axis 2 of the test parts")
    ap.add_argument("--changes", type=Path, help="cm3 moved per log and class pair, benchmark labels to labels")
    ap.add_argument("--overview", type=Path, help="the picture of three logs (scripts/paper/make_figures.py --figs overview)")
    ap.add_argument("--baselines", type=Path)
    ap.add_argument("--audit", type=Path)
    ap.add_argument("--code-commit", default="")
    ap.add_argument("--doi", default="", help="the Zenodo DOI (reserve it before the upload): README, CITATION, Croissant")
    ap.add_argument("--date", default="", help="the publication date, YYYY-MM-DD")
    ap.add_argument("--docs-only", action="store_true", help="rewrite the documents and checksums, keep the volumes")
    ap.add_argument("--zenodo", action="store_true")
    ap.add_argument("--keep-ids", action="store_true", help="keep the internal log ids (DUB_n, dub_n), no log_NN")
    a = ap.parse_args()
    out, rel, bench = a.out, a.release, a.benchmark_release
    logs = sorted((p.name[:-7] for p in (rel / "logs").glob("*.nii.gz")), key=lambda c: int(c.split("_")[1]))
    gold_dir = a.gold_dir or (rel / "gold")
    parts = sorted(p.name[:-7] for p in gold_dir.glob("*.nii.gz"))
    ids = {} if a.keep_ids else public_ids()
    stems = json.loads(STEMS.read_text()) if STEMS.exists() else None
    bench_date = bench.name.removeprefix("final_labels_")
    for d in FOLDERS:
        (out / d).mkdir(parents=True, exist_ok=True)
    if not a.docs_only:
        for c in logs:
            meta = json.loads((Path("data/annotation/cases") / c / "meta.json").read_text())
            link_or_copy(Path(meta["ct"]), out / "train" / c / "ct.nii.gz")
            link_or_copy(rel / "logs" / f"{c}.nii.gz", out / "train" / c / "labels.nii.gz")
            link_or_copy(bench / "logs" / f"{c}.nii.gz", out / "train" / c / "labels_benchmark.nii.gz")
            if a.masks and (a.masks / f"{c}.nii.gz").exists():
                link_or_copy(a.masks / f"{c}.nii.gz", out / "train" / c / "convention_mask.nii.gz")
        for p in parts:
            link_or_copy(Path("data/raw/images") / f"{p}_0000.nii.gz", out / "test" / p / "ct.nii.gz")
            link_or_copy(gold_dir / f"{p}.nii.gz", out / "test" / p / "labels.nii.gz")
            if (a.hand_dir / f"{p}.nii.gz").exists():
                link_or_copy(a.hand_dir / f"{p}.nii.gz", out / "test" / p / "labels_hand.nii.gz")
        prov = next((r / "provenance" for r in (rel, bench) if (r / "provenance").exists()), None)
        for p in sorted(prov.iterdir()) if prov else []:         # <log>/, gold/ and the release's own checks
            rec = out / "labelling_records"
            if p.is_dir():
                shutil.copytree(p, rec / "test" if p.name == "gold" else rec / "train" / p.name, dirs_exist_ok=True)
            else:
                shutil.copy2(p, rec / p.name)
        print(f"volumes: {len(logs)} training logs, {len(parts)} test parts", flush=True)
    # tables
    geo, test_geo = read_csv(a.geometry), read_csv(a.test_geometry)
    vol_rows = volume_rows(read_csv(rel / "volumes.csv"))
    for name, rows in (("class_volumes.csv", class_volume_rows(vol_rows)),
                       ("conventions.csv", convention_rows(read_csv(a.conventions))),
                       ("label_changes.csv", change_rows(read_csv(a.changes))),
                       ("scan_settings.csv", scan_setting_rows(read_csv(a.acquisition), logs))):
        if rows:
            write_csv(out / "tables" / name, rows)
    if stems:
        (out / "tables" / "stems.json").write_text(json.dumps(
            {"about": "Logs cut from the same tree, found by comparing the end faces of the scans; every match was checked by eye. "
                      "Keep the logs of one tree on one side of a split. In 'evidence', face a is the end of a log with the "
                      "lowest slice number and face b the other end.",
             **{k: v for k, v in stems.items() if k not in ("about", "release")}}, indent=1))
    # benchmark and viewer
    (out / "benchmark" / "splits.json").write_text(json.dumps(splits(logs, parts, stems), indent=1))
    shutil.copy2(HERE / "evaluate.py", out / "benchmark" / "evaluate.py")
    (out / "benchmark" / "dataset.json").write_text(json.dumps(
        {"name": TITLE, "version": a.version, "labels": {str(i): n for i, n in enumerate(NAMES)},
         "label_priority": "insect galleries > crack > rot > bark > knot > background > healthy wood",
         "convention_mask": {"1": "inner bark", "2": "seam between bark and wood", "3": "both"},
         "train": logs, "test": parts, "test_logs": sorted(GOLD_LOGS, key=lambda c: int(c.split("_")[1])),
         "label_releases": {"train/*/labels.nii.gz": rel.name, "train/*/labels_benchmark.nii.gz": bench.name,
                            "test/*/labels.nii.gz": gold_dir.name if a.gold_dir else f"{rel.name}/gold"}, "code_commit": a.code_commit}, indent=1))
    for p in sorted((HERE / "viewer").iterdir()):
        if p.is_file():
            shutil.copy2(p, out / "viewer" / p.name)
    # documents
    if (bench / "README.md").exists():
        (out / "labelling_records" / f"history_{bench_date}.md").write_text((bench / "README.md").read_text())
    if a.overview and a.overview.exists():
        shutil.copy2(a.overview, out / "docs" / "overview.jpg")
    lengths = sorted(float(r["length_m"]) for r in geo if r.get("length_m"))
    section = lambda p, missing: (Path(p).read_text().strip() if p and Path(p).exists() else missing)  # noqa: E731
    vals = {"VERSION": a.version, "RELEASE": rel.name, "CODE_COMMIT": a.code_commit or "unknown", **REVIEW,
            "REPO_URL": REPO_URL, "BENCH_RELEASE": bench.name, "BENCH_DATE": bench_date,
            "DOI_LINE": f"DOI: [{a.doi}](https://doi.org/{a.doi}). " if a.doi else "",
            "CITE_DOI": f" (https://doi.org/{a.doi})" if a.doi else "",
            "CFF_EXTRA": "".join([f'doi: "{a.doi}"\n' if a.doi else "", f'date-released: "{a.date}"\n' if a.date else ""]),
            "N_LOGS": len(logs), "N_PARTS": len(parts), "VOLUMES_TABLE": volumes_table(vol_rows),
            "LENGTHS": (f"{lengths[0]:.2f}-{lengths[-1]:.2f} m (median {lengths[len(lengths) // 2]:.2f} m, "
                        f"{sum(lengths):.1f} m in total)") if lengths else "0.49-0.72 m",
            "BASELINES": section(a.baselines, "_Scores of the baseline models are added when the benchmark runs finish._"),
            "AUDIT": section(a.audit, "_The blind point audit is in progress; its results go here._")}
    for src, dst in (("docs/DATASHEET.md", "docs/DATASHEET.md"), ("docs/LABELLING.md", "docs/LABELLING.md"),
                     ("docs/BENCHMARK.md", "docs/BENCHMARK.md"), ("docs/TABLES.md", "tables/README.md"),
                     ("docs/RECORDS.md", "labelling_records/README.md"), ("LICENSE.md", "LICENSE.md"),
                     ("CITATION.cff", "CITATION.cff"), ("CHANGELOG.md", "CHANGELOG.md")):
        (out / dst).write_text(fill((HERE / src).read_text(), vals))
    if ids:
        renumber(out, ids)
        logs, parts = [renumber_text(c, ids) for c in logs], [renumber_text(p, ids) for p in parts]
    if geo:
        write_csv(out / "tables" / "overview.csv", overview_rows(geo + test_geo, ids, stems))
    sample = [renumber_text(c, ids) if renumber_text(c, ids) in have else have[0] for c, have in zip(SAMPLE, (logs, parts))]
    # the README last: its download table needs the sizes of the other files
    # (left out of the sizes: the README itself and the checksums, which on a rebuild are those of the previous build)
    z = {k: [p for p in v if p not in (out / "README.md", out / "SHA256SUMS.txt")] for k, v in zenodo_zips(out, sample).items()}
    raw = {k: sum(p.stat().st_size for p in v) for k, v in z.items()}
    docs = zip_size(z["2_docs_tables_tools.zip"], out)
    vals.update(SAMPLE_TRAIN=sample[0], SAMPLE_TEST=sample[1], SIZE_1=human(raw["1_sample_one_log.zip"]), SIZE_2=human(docs),
                SIZE_3=human(docs + raw["3_test_set.zip"]),
                SIZE_45=human(sum(v for k, v in raw.items() if k.startswith(("4_", "5_")))),
                SIZE_6=human(zip_size(z["6_labelling_records.zip"], out)))
    readme = fill((HERE / "docs" / "README.md").read_text(), vals)
    (out / "README.md").write_text(renumber_text(readme, ids) if ids else readme)
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    sums = {p: sha256(p) for p in files}
    (out / "SHA256SUMS.txt").write_text("".join(f"{h}  {p.relative_to(out)}\n" for p, h in sums.items()))
    print(f"package: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e9:.1f} GB -> {out}", flush=True)
    if a.zenodo:
        flat = out.parent / (out.name + ".zenodo")
        flat.mkdir(exist_ok=True)
        for name, members in zenodo_zips(out, sample).items():
            if a.docs_only and name[0] in "345" and (flat / name).exists():      # volumes only, unchanged
                continue
            make_zip(flat / (name + ".tmp"), members, out, a.date)      # a broken run must not leave half a zip behind
            (flat / (name + ".tmp")).replace(flat / name)
        shutil.copy2(out / "README.md", flat / "0_README.md")
        if (out / "docs" / "overview.jpg").exists():
            shutil.copy2(out / "docs" / "overview.jpg", flat / "0_overview.jpg")
        kinds = {".zip": "application/zip", ".md": "text/markdown", ".jpg": "image/jpeg"}
        about = {"0_README.md": "What the dataset holds and which file to download.",
                 "0_overview.jpg": "Three training logs with their labels."}
        listing = [{"name": p.name, "sha256": sha256(p), "bytes": p.stat().st_size, "format": kinds[p.suffix],
                    "about": about.get(p.name) or next(v for k, v in ZIP_ABOUT.items() if p.name.startswith(k))}
                   for p in sorted(flat.iterdir()) if p.name != "croissant.json"]
        table = out / "tables" / "class_volumes.csv"
        cr = croissant(a.version, listing, {"sha256": sums.get(table, ""), "bytes": table.stat().st_size if table.exists() else 0},
                       a.doi, a.date)
        (flat / "croissant.json").write_text(json.dumps(cr, indent=1))
        print(f"zenodo: {len(listing) + 1} files, {sum(f['bytes'] for f in listing) / 1e9:.1f} GB -> {flat}")


if __name__ == "__main__":
    main()
