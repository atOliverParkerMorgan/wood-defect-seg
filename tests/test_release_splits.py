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
