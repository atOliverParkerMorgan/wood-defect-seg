"""`wood-seg annotate bark`: per-log outputs."""
import json
from pathlib import Path

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")

from typer.testing import CliRunner  # noqa: E402

from bark_phantom import phantom_case  # noqa: E402
from wood_seg.annotation.bark.commands import jobs  # noqa: E402
from wood_seg.annotation.bark.pipeline import BarkResult  # noqa: E402
from wood_seg.annotation.cli import app  # noqa: E402


def test_bark_command_writes_outputs(tmp_path):
    case_dir = phantom_case(tmp_path)
    r = CliRunner().invoke(app, ["bark", "--only", "T", "--cases-root", str(case_dir.parent)])
    assert r.exit_code == 0, r.output
    for f in ("boundary.npz", "sectors.json", "examples.npz", "qa.png"):
        assert (case_dir / "bark" / f).exists()
    res = BarkResult.load(case_dir / "bark" / "boundary.npz")
    assert res.slices.min() >= 3 and res.slices.max() < 21
    secs = json.loads((case_dir / "bark" / "sectors.json").read_text())
    assert secs and all(s["case"] == "T" for s in secs)
    assert "[bark] T:" in r.output


def test_jobs_lists_cases_sorted(tmp_path):
    for c in ("DUB_9", "DUB_10"):
        phantom_case(tmp_path, name=c)
    js = jobs(tmp_path / "cases", False, Path("x"), Path("y"))
    assert [j["case"] for j in js] == ["DUB_10", "DUB_9"]
    assert js[0]["range"] == (2, 3, 21) and len(js[0]["voters"]) == 2


def test_bark_command_unknown_case_fails(tmp_path):
    case_dir = phantom_case(tmp_path)
    r = CliRunner().invoke(app, ["bark", "--only", "NOPE", "--cases-root", str(case_dir.parent)])
    assert r.exit_code != 0


def test_pool_skips_logs_with_few_bark_examples(tmp_path):
    import numpy as np

    from wood_seg.annotation.bark.commands import _pool

    for name, n_bark in (("big", 6000), ("small", 10), ("me", 9000)):
        d = tmp_path / name / "bark"
        d.mkdir(parents=True)
        np.savez(d / "examples.npz", X=np.zeros((n_bark + 5, 3)), y=np.r_[np.ones(n_bark), np.zeros(5)])
    X, y = _pool(tmp_path, "me")
    assert int(y.sum()) == 6000
