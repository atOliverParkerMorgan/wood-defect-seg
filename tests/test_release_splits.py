"""The dataset package's splits (scripts/release_v1/package.py): tree-grouped folds never split a stem."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("package_v1", ROOT / "scripts" / "release_v1" / "package.py")
pkg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pkg)

STEMS = {"stems": {"S1": ["DUB_18", "DUB_22", "DUB_40"], "S2": ["DUB_14", "DUB_17"], "S6": ["DUB_10", "dub_1"]}}
LOGS = [f"DUB_{i}" for i in (2, 4, 6, 8, 9, 10, 12, 13, 14, 17, 18, 22, 40)]


def test_stem_folds_keep_stems_together_and_cover_every_log():
    folds = pkg.stem_folds(LOGS, STEMS)
    assert len(folds) == pkg.CV_FOLDS
    tests = [c for f in folds for c in f["test"]]
    assert sorted(tests) == sorted(LOGS)                      # every log tested exactly once
    for f in folds:
        assert not set(f["test"]) & set(f["train"])
        for g in STEMS["stems"].values():
            g = [c for c in g if c in LOGS]
            assert set(g) <= set(f["test"]) or not set(g) & set(f["test"])   # a stem is never split
    sizes = sorted(len(f["test"]) for f in folds)
    assert sizes[-1] - sizes[0] <= 2


def test_real_stems_file_gives_five_balanced_folds():
    stems = json.loads((ROOT / "configs" / "stems.json").read_text())
    logs = [c for g in stems["stems"].values() for c in g if c.startswith("DUB")] + \
           [c for c in stems["single"] if c.startswith("DUB")]
    assert len(logs) == 31
    s = pkg.splits(logs, ["dub_1_part0"], stems)
    assert {"train", "test", "lolo_test", "cv_logs", "cv_stems"} <= set(s)
    sizes = [len(f["test"]) for f in s["cv_stems"]]
    assert sum(sizes) == 31 and max(sizes) - min(sizes) <= 1
    assert "cv_stems" not in pkg.splits(logs, ["dub_1_part0"])   # no stems file: the old splits only


LOGS6 = ["DUB_2", "DUB_4", "DUB_6", "DUB_9", "DUB_10", "DUB_19"]
PARTS = ["dub_1_part0", "dub_3_part0", "dub_5_part0"]


def _inputs(tmp_path):
    """Everything package.py reads, tiny: two label releases, CTs, hand labels, masks and tables."""
    import nibabel as nib
    import numpy as np
    data, new, old = tmp_path / "data", tmp_path / "final_labels_2026-12-24", tmp_path / "final_labels_2026-12-02"

    def vol(p, value=1):
        p.parent.mkdir(parents=True, exist_ok=True)
        a = np.full((6, 6, 6), 1, np.uint8)
        a[2:4, 2:4, 2:4] = value
        nib.save(nib.Nifti1Image(a, np.eye(4)), str(p))

    for c in LOGS6:
        vol(new / "logs" / f"{c}.nii.gz", 5)
        vol(old / "logs" / f"{c}.nii.gz", 1)
        vol(tmp_path / "masks" / f"{c}.nii.gz", 2)
        case = data / "annotation" / "cases" / c
        vol(case / "ct.nii.gz")
        (case / "meta.json").write_text(json.dumps({"ct": str(case / "ct.nii.gz")}))
        rec = old / "provenance" / c
        rec.mkdir(parents=True)
        (rec / "pins.json").write_text(json.dumps({"case": c}))
    (old / "provenance" / "gold").mkdir()
    for p in PARTS:
        vol(new / "gold" / f"{p}.nii.gz", 2)
        vol(data / "raw" / "images" / f"{p}_0000.nii.gz")
        vol(data / "raw" / "labels" / f"{p}.nii.gz")
        (old / "provenance" / "gold" / f"{p}.build.json").write_text(json.dumps({"case": p}))
    (old / "provenance" / "qa_summary.json").write_text("{}")
    (old / "README.md").write_text("# Release old\n\nBark on DUB_2, see logs/ and gold/. TODO of that time.\n")
    (new / "README.md").write_text("internal notes\n")
    cls = pkg.NAMES
    (new / "volumes.csv").write_text("name,kind," + ",".join(cls) + "\n" + "".join(
        f"{c},{'gold' if '_part' in c else 'log'}," + ",".join("1.0" for _ in cls) + "\n" for c in LOGS6 + PARTS))
    geo = ("log,shape,spacing_mm,log_axis,length_m,scored_length_m,diameter_median_mm,diameter_min_mm,diameter_max_mm,"
           "material_litres\n")
    for name, cases in (("geometry.csv", LOGS6), ("geometry_test.csv", PARTS)):
        (tmp_path / name).write_text(geo + "".join(f"{c},6x6x6,1.000x1.000x1.000,2,0.006,0.006,5,5,5,0.1\n" for c in cases))
    (tmp_path / "conventions.csv").write_text("log,family,seam_class,author_pins,claude_pins\n" + "".join(
        f"{c},ordinary,{'Insect damage' if c == 'DUB_4' else 'Background (air)'},3,0\n" for c in LOGS6))
    (tmp_path / "acquisition.csv").write_text("log,KVP,SpacingBetweenSlices,error\nDUB_2,130,,\nDUB_32,,,truncated\n")
    (tmp_path / "changes.csv").write_text("log,from (labels_benchmark),to (labels),cm3\nDUB_2,Healthy wood,Insect,0.008\n")
    (tmp_path / "audit.md").write_text("Audit: 700 points.\n")
    (tmp_path / "baselines.md").write_text("| model | mean |\n|---|---|\n")
    (tmp_path / "overview.jpg").write_bytes(b"jpg")
    return new, old


def _build(tmp_path, *extra):
    """A tiny package built by package.py (cwd = tmp_path), with its Zenodo set; returns (package, zenodo)."""
    import subprocess
    import sys
    out = tmp_path / "pkg"
    if not (tmp_path / "data").exists():
        _inputs(tmp_path)
    args = ["--release", "final_labels_2026-12-24", "--benchmark-release", "final_labels_2026-12-02", "--masks", "masks",
            "--conventions", "conventions.csv", "--acquisition", "acquisition.csv", "--geometry", "geometry.csv",
            "--test-geometry", "geometry_test.csv", "--changes", "changes.csv", "--overview", "overview.jpg", "--audit",
            "audit.md", "--baselines", "baselines.md", "--code-commit", "abc1234", "--zenodo", *extra]
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "release_v1" / "package.py"), str(out), *args], cwd=tmp_path,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out, tmp_path / "pkg.zenodo"


def _check(*args):
    import subprocess
    import sys
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "release_v1" / "check_package.py"), *map(str, args)],
                          capture_output=True, text=True)


def _problems(r, todo=False):
    """check_package's findings; the TODOs that wait for the author's own numbers are left out unless asked for."""
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("FIX: ")]
    return [ln for ln in lines if ("stand-in text 'TODO'" in ln) == todo]


def test_built_package_passes_its_check_and_the_zips_unpack_into_one_folder(tmp_path):
    import zipfile
    out, z = _build(tmp_path, "--version", "1.0.0-rc3")
    r = _check(out, "--draft")
    assert not _problems(r), r.stdout
    assert sorted(p.name for p in z.iterdir()) == [
        "0_README.md", "0_overview.jpg", "1_sample_one_log.zip", "2_docs_tables_tools.zip", "3_test_set.zip",
        "4_training_labels.zip", "5_training_ct_logs_01-14.zip", "6_labelling_records.zip", "croissant.json"]
    unpacked = tmp_path / "unpacked"
    for p in sorted(z.glob("*.zip")):
        zipfile.ZipFile(p).extractall(unpacked)
    assert [p.name for p in unpacked.iterdir()] == ["oak-ct-defects"]
    files = lambda d: {str(p.relative_to(d)): p.read_bytes() for p in d.rglob("*") if p.is_file()}  # noqa: E731
    assert files(unpacked / "oak-ct-defects") == files(out)
    sample = set(zipfile.ZipFile(z / "1_sample_one_log.zip").namelist())
    assert {"oak-ct-defects/README.md", "oak-ct-defects/train/log_06/ct.nii.gz", "oak-ct-defects/test/log_33_part0/ct.nii.gz",
            "oak-ct-defects/viewer/view_log.py"} <= sample
    r = _check(out)                                          # not a draft: an rc version and no DOI are refused
    assert r.returncode == 1 and "doi" in r.stdout and "release-candidate" in r.stdout


def test_a_rebuild_gives_the_same_zips(tmp_path):
    _, z = _build(tmp_path, "--version", "1.0.0", "--date", "2026-12-20")
    before = {p.name: p.read_bytes() for p in z.iterdir()}
    _build(tmp_path, "--version", "1.0.0", "--date", "2026-12-20")
    assert {p.name: p.read_bytes() for p in z.iterdir()} == before


def test_package_with_doi_passes_the_final_check_except_the_authors_todos(tmp_path):
    out, z = _build(tmp_path, "--version", "1.0.0", "--doi", "10.5281/zenodo.123", "--date", "2026-12-20")
    r = _check(out)
    assert not _problems(r), r.stdout
    assert all("docs/LABELLING.md" in ln for ln in _problems(r, todo=True))
    assert 'doi: "10.5281/zenodo.123"' in (out / "CITATION.cff").read_text()
    cr = json.loads((z / "croissant.json").read_text())
    assert cr["datePublished"] == "2026-12-20"
    ids = [d["@id"] for d in cr["distribution"]]
    assert len(ids) == len(set(ids)) and {"train_ct", "test_labels", "class_volumes.csv"} <= set(ids)
    urls = [d["contentUrl"] for d in cr["distribution"] if d["@id"] == "3_test_set.zip"]
    assert urls == ["https://zenodo.org/records/123/files/3_test_set.zip?download=1"]
    assert not (out / "croissant.json").exists()             # it describes the record's files, not the unpacked folder


def test_tables_have_plain_names_and_the_public_log_numbers(tmp_path):
    out, _ = _build(tmp_path)
    rows = {n: pkg.read_csv(out / "tables" / f"{n}.csv") for n in ("overview", "class_volumes", "conventions",
                                                                  "label_changes", "scan_settings")}
    o = {r["case"]: r for r in rows["overview"]}
    assert (o["log_06"]["scan_name"], o["log_06"]["set"], o["log_06"]["stem"]) == ("DUB_10", "train", "S6")
    assert (o["log_33_part0"]["log"], o["log_33_part0"]["scan_name"], o["log_33_part0"]["set"]) == ("log_33", "dub_3", "test")
    assert {"case", "set", "healthy_wood_cm3", "insect_galleries_cm3", "ignore_cm3"} <= set(rows["class_volumes"][0])
    assert {r["seam_class"] for r in rows["conventions"]} == {"Insect galleries", "Background (air)"}
    assert rows["conventions"][0]["author_drawings"] == "3" and rows["conventions"][0]["bark_type"] == "ordinary"
    assert rows["label_changes"] == [{"log": "log_01", "class_in_labels_benchmark": "Healthy wood",
                                      "class_in_labels": "Insect galleries", "volume_cm3": "0.008"}]
    assert rows["scan_settings"] == [{"log": "log_01", "KVP": "130"}]      # no empty columns, no scan outside the package
    texts = [p for p in out.rglob("*") if p.is_file() and p.suffix in pkg.TEXT_SUFFIXES and p.name != "overview.csv"]
    assert not [p.name for p in texts if "DUB_2" in p.read_text() or "dub_1" in p.read_text()]


def test_check_catches_a_changed_volume_a_placeholder_a_stray_file_and_a_wrong_zip(tmp_path):
    import zipfile
    out, z = _build(tmp_path)
    (out / "train" / "log_01" / "labels.nii.gz").write_bytes(b"changed")
    (out / "LICENSE.md").write_text((out / "LICENSE.md").read_text() + "\n{SOMETHING}\n")
    (out / "notes.txt").write_text("stray")
    with zipfile.ZipFile(z / "6_labelling_records.zip", "a") as f:
        f.writestr("oak-ct-defects/README.md", "twice")
    r = _check(out, "--draft")
    assert r.returncode == 1
    for want in ("train/log_01/labels.nii.gz: checksum differs", "{SOMETHING}", "unexpected notes.txt", "README.md is in 2 zips"):
        assert want in r.stdout, want


def test_no_text_of_the_package_calls_the_test_set_gold(tmp_path):
    out, z = _build(tmp_path)
    for p in [*out.rglob("*.md"), *out.rglob("*.csv"), z / "croissant.json", out / "benchmark" / "splits.json"]:
        if not p.name.startswith("history_") and p != out / "labelling_records" / "README.md":
            assert "gold" not in p.read_text().lower().replace("goldstandard", ""), p.name
