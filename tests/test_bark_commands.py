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


def test_presence_gate_veto_comes_from_hand_labels_on_gold_and_models_on_logs(tmp_path):
    import numpy as np

    from wood_seg.annotation import volumes
    from wood_seg.annotation.bark.commands import presence_gate

    hand = np.zeros((4, 4, 4), np.uint8)
    hand[0] = 4
    cons = np.zeros((4, 4, 4), np.uint8)
    cons[:, 0] = 4
    volumes.save_labels(tmp_path / "part.nii.gz", hand, np.eye(4))
    volumes.save_labels(tmp_path / "log" / "consensus.nii.gz", cons, np.eye(4))
    gold_job = {"case": "dub_0_part0", "label": str(tmp_path / "part.nii.gz"), "out": str(tmp_path / "g")}
    log_job = {"case": "DUB_0", "label": None, "out": str(tmp_path / "log")}

    assert presence_gate(gold_job, gold=True) == (None, None)            # the gold layers of round 3: no gate
    pooled, veto = presence_gate(gold_job, gold=True, gold_gate=True)
    assert pooled is not None and (veto == (hand == 4)).all()             # the hand labels' bark
    one = np.zeros((4, 4, 4), np.uint8)
    one[:, :, 0] = 4
    two = one.copy()
    two[:, :, 1] = 4                                                      # only one voter: a tie goes to wood
    for k, v in enumerate((one, two)):
        volumes.save_labels(tmp_path / f"v{k}.nii.gz", v, np.eye(4))
    _, veto = presence_gate({**gold_job, "voters": [str(tmp_path / "v0.nii.gz"), str(tmp_path / "v1.nii.gz")]},
                            gold=True, gold_gate=True)
    assert (veto == ((hand == 4) | (one == 4))).all()                     # or both held-out models' bark
    pooled, veto = presence_gate(log_job, gold=False)
    assert pooled is not None and (veto == (cons == 4)).all()
    _, veto = presence_gate({**log_job, "out": str(tmp_path / "none")}, gold=False)
    assert veto is None
