"""GPU stage 2: raw labelmaps are checked against the stored voters before the logs use them."""
import json

import nibabel as nib
import numpy as np

from wood_seg.annotation.rot import stage2
from wood_seg.postprocessing.rules import postprocess

PAIR = ["d2:e02_baseline", "d11:e02_baseline"]


def _log():
    v = np.zeros((40, 40, 40), np.uint8)
    v[5:35, 5:35, 5:35] = 1                                  # wood
    v[15:25, 15:25, 15:25] = 3                               # rot
    v[19:21, 19:21, 10:30] = 5                               # a crack through it
    return v


def _save(p, a):
    p.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(a, np.eye(4)), str(p))


def test_jobs_are_voter_major(tmp_path):
    for c in ("DUB_2", "DUB_10"):
        (tmp_path / c).mkdir()
        (tmp_path / c / "meta.json").write_text("{}")
    jobs = stage2.jobs(tmp_path, PAIR)
    assert [j[0] for j in jobs] == [PAIR[0]] * 2 + [PAIR[1]] * 2
    assert [j[2] for j in jobs[:2]] == ["DUB_10", "DUB_2"]


def test_finish_sets_raw_voters_only_when_both_match(tmp_path):
    raw = _log()
    stored = postprocess(raw)[0]
    case = tmp_path / "cases" / "DUB_9"
    out = tmp_path / "stage2"
    _save(case / "v0.nii.gz", stored)
    _save(case / "v1.nii.gz", stored)
    (case / "meta.json").write_text(json.dumps({"case": "DUB_9", "voters": [str(case / "v0.nii.gz"),
                                                                             str(case / "v1.nii.gz")]}))
    _save(stage2.raw_path(out, PAIR[0], "DUB_9"), raw)
    rep = stage2.finish(case, PAIR, out)
    assert not rep["ok"] and "missing" in rep["reason"]
    other = raw.copy()
    other[5:35, 5:35, 5:20] = 0                              # not the stored voter's prediction
    _save(stage2.raw_path(out, PAIR[1], "DUB_9"), other)
    rep = stage2.finish(case, PAIR, out)
    assert not rep["ok"] and "raw_voters" not in json.loads((case / "meta.json").read_text())
    _save(stage2.raw_path(out, PAIR[1], "DUB_9"), raw)
    rep = stage2.finish(case, PAIR, out)
    assert rep["ok"] and rep["voters"][PAIR[0]]["agree_with_stored"] == 1.0
    meta = json.loads((case / "meta.json").read_text())
    assert meta["raw_voters"] == [str(stage2.raw_path(out, s, "DUB_9")) for s in PAIR]
    assert meta["voters"] == [str(case / "v0.nii.gz"), str(case / "v1.nii.gz")]   # stored voters stay
