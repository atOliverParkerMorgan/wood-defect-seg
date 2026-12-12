"""Phase 1 training folds (scripts/release_v1/phase1/splits.py): no stem on both sides, at most 10 folds per layout,
the same cross-validation folds as the package's cv_stems."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


sp = _mod("scripts/release_v1/phase1/splits.py", "p1_splits")
pkg = _mod("scripts/release_v1/package.py", "package_v1_p1")
STEMS = json.loads((ROOT / "configs" / "stems.json").read_text())
LOGS = sorted([c for g in STEMS["stems"].values() for c in g if c.startswith("DUB")] +
              [c for c in STEMS["single"] if c.startswith("DUB")], key=sp.num)
PARTS = [f"dub_{n}_part{k}" for n in (1, 5, 11, 37) for k in range(5)] + ["dub_3_part0"]
CASES = LOGS + PARTS
SM = sp.stem_map(STEMS)


def test_counts_are_checked_so_fold_numbers_cannot_shift():
    with pytest.raises(SystemExit):
        sp.folds(CASES[:-1], STEMS)


def test_bench_layout_official_and_leak_free_official():
    f = sp.folds(CASES, STEMS, "bench")
    assert len(f) == 7
    assert f[5]["train"] == LOGS and sorted(f[5]["val"]) == sorted(PARTS)
    assert set(LOGS) - set(f[6]["train"]) == {"DUB_10", "DUB_19"}      # dub_1's stem-mates (S6)
    for k in range(5):
        held = {sp.gold_of(c) for c in f[k]["val"]}
        assert len(held) == 1 and not any(sp.gold_of(c) in held for c in f[k]["train"] if "_part" in c)


def test_cvscale_layout_never_splits_a_stem_and_matches_the_package():
    f = sp.folds(CASES, STEMS, "cvscale")
    assert len(f) == 10
    cv = pkg.stem_folds(LOGS, STEMS)
    for k in range(5):
        assert f[k]["val"] == cv[k]["test"]
        tr = {SM[c] for c in f[k]["train"] if c in SM}
        te = {SM[c] for c in f[k]["val"] if c in SM}
        assert not tr & te
    assert sorted(c for k in range(5) for c in f[k]["val"]) == sorted(LOGS)
    sizes = [len(f[k]["train"]) for k in range(5, 10)]
    assert sizes == [4, 4, 8, 8, 16]
    assert set(f[7]["train"]) >= set(f[5]["train"]) and set(f[9]["train"]) >= set(f[7]["train"])   # nested, seed 0
    assert set(f[8]["train"]) >= set(f[6]["train"])                                                   # nested, seed 1
    for k in (5, 6, 7, 8):                       # 4 and 8 logs: one per stem (7 stems + 13 singles is plenty)
        stems_of = [SM.get(c, c) for c in f[k]["train"]]
        assert len(stems_of) == len(set(stems_of))
