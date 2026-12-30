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
    assert {"train", "test", "lolo_gold", "cv_logs", "cv_stems"} <= set(s)
    sizes = [len(f["test"]) for f in s["cv_stems"]]
    assert sum(sizes) == 31 and max(sizes) - min(sizes) <= 1
    assert "cv_stems" not in pkg.splits(logs, ["dub_1_part0"])   # no stems file: the old splits only


def _build(tmp_path, *extra):
    """A tiny package built by package.py (cwd = tmp_path), with its Zenodo set; returns (package, zenodo)."""
    import subprocess
    import sys
    import nibabel as nib
    import numpy as np
    rel = tmp_path / "release"
    logs = ["DUB_2", "DUB_4", "DUB_6", "DUB_9", "DUB_10", "DUB_19"]
    parts = ["dub_1_part0", "dub_5_part0"]
    vol = nib.Nifti1Image(np.ones((4, 4, 4), np.uint8), np.eye(4))
    for c in logs:
        (rel / "logs").mkdir(parents=True, exist_ok=True)
        nib.save(vol, str(rel / "logs" / f"{c}.nii.gz"))
        case = tmp_path / "data" / "annotation" / "cases" / c
        case.mkdir(parents=True)
        nib.save(vol, str(case / "ct.nii.gz"))
        (case / "meta.json").write_text(json.dumps({"ct": str(case / "ct.nii.gz")}))
    (rel / "gold").mkdir()
    (tmp_path / "data" / "raw" / "images").mkdir(parents=True)
    for p in parts:
        nib.save(vol, str(rel / "gold" / f"{p}.nii.gz"))
        nib.save(vol, str(tmp_path / "data" / "raw" / "images" / f"{p}_0000.nii.gz"))
    (rel / "README.md").write_text("# labelling\n")
    cls = pkg.NAMES[1:7]
    (rel / "volumes.csv").write_text("name,kind," + ",".join(cls) + "\n" +
                                     "".join(f"{c},{'gold' if '_part' in c else 'log'}," + ",".join("1.0" for _ in cls) + "\n"
                                             for c in logs + parts))
    out = tmp_path / "pkg"
    (tmp_path / "audit.md").write_text("Audit: 700 points.\n")
    (tmp_path / "baselines.md").write_text("| model | mean |\n")
    extra = ("--audit", str(tmp_path / "audit.md"), "--baselines", str(tmp_path / "baselines.md"), *extra)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "release_v1" / "package.py"), str(out), "--release",
                        str(rel), "--code-commit", "abc1234", "--zenodo", *extra], cwd=tmp_path, capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    return out, tmp_path / "pkg.zenodo"


def _check(*args):
    import subprocess
    import sys
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "release_v1" / "check_package.py"), *map(str, args)],
                          capture_output=True, text=True)


def test_built_package_passes_its_check_and_zenodo_set_is_flat(tmp_path):
    out, z = _build(tmp_path, "--version", "1.0.0-rc3")
    r = _check(out, "--draft")
    assert r.returncode == 0, r.stdout
    assert not [p for p in z.iterdir() if p.is_dir()]
    assert (z / "metadata.tar").exists()
    cr = json.loads((out / "croissant.json").read_text())
    readme = (out / "README.md").read_text()
    for k in ("N_DRAWINGS", "N_RECORDS", "RECORDS_HELD"):
        assert pkg.REVIEW[k] in readme and pkg.REVIEW[k] in json.dumps(cr)
    r = _check(out)                                          # not a draft: an rc version and no DOI are refused
    assert r.returncode == 1 and "doi" in r.stdout and "release-candidate" in r.stdout


def test_package_with_doi_passes_the_final_check(tmp_path):
    out, _ = _build(tmp_path, "--version", "1.0.0", "--doi", "10.5281/zenodo.123", "--date", "2026-12-20")
    r = _check(out)
    assert r.returncode == 0, r.stdout
    assert 'doi: "10.5281/zenodo.123"' in (out / "CITATION.cff").read_text()
    assert json.loads((out / "croissant.json").read_text())["datePublished"] == "2026-12-20"


def test_check_catches_a_changed_volume_and_a_leftover_placeholder(tmp_path):
    out, _ = _build(tmp_path)
    (out / "logs" / "log_01" / "labels.nii.gz").write_bytes(b"changed")
    (out / "LICENSE.md").write_text((out / "LICENSE.md").read_text() + "\n{SOMETHING}\n")
    r = _check(out, "--draft")
    assert r.returncode == 1
    assert "log_01/labels.nii.gz: checksum differs" in r.stdout and "{SOMETHING}" in r.stdout
