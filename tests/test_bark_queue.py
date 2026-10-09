"""Agent queue for disputed bark sectors."""
import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")

from bark_phantom import dispute_sectors, phantom_case  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _cloud_bark():
    spec = importlib.util.spec_from_file_location("cloud_bark", REPO / "scripts" / "cloud_bark.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bark_tasks_lists_only_disputed(tmp_path):
    from typer.testing import CliRunner

    from wood_seg.annotation.cli import app

    case_dir = phantom_case(tmp_path)
    runner = CliRunner()
    assert runner.invoke(app, ["bark", "--only", "T", "--cases-root", str(case_dir.parent)]).exit_code == 0
    dispute_sectors(case_dir, 2)
    r = runner.invoke(app, ["bark-tasks", "--cases-root", str(case_dir.parent), "--gold-root", str(tmp_path / "nogold"),
                            "--out", str(tmp_path / "q")])
    assert r.exit_code == 0, r.output
    tasks = json.loads((tmp_path / "q" / "tasks.json").read_text())["tasks"]
    secs = json.loads((case_dir / "bark" / "sectors.json").read_text())
    assert len(tasks) == 2 and {t["id"] for t in tasks} == {s["id"] for s in secs if s["disputed"]}
    assert all((tmp_path / "q" / t["image"]).exists() and len(t["options"]) >= 2 for t in tasks)


def test_import_maps_numbers_to_options():
    cb = _cloud_bark()
    local = {"T:a0:z0": {"options": ["A", "C"], "case": "T"}}
    assert cb.normalise({"id": "T:a0:z0", "choice": "2", "confidence": 0.9}, local)["choice"] == "C"
    assert cb.normalise({"id": "T:a0:z0", "choice": "no bark", "confidence": 0.9}, local)["choice"] == "no bark"
    assert cb.normalise({"id": "T:a0:z0", "choice": "none correct", "confidence": 0.9}, local)["choice"] == "none"
    assert cb.normalise({"id": "T:a0:z0", "choice": "7", "confidence": 0.9}, local)["choice"] == "none"
    assert cb.normalise({"id": "T:a0:z0", "choice": 1, "confidence": "0.8"}, local) == \
        {"id": "T:a0:z0", "case": "T", "choice": "A", "confidence": 0.8, "reason": "", "rev": ""}


def test_import_uses_the_options_the_agent_saw(tmp_path):
    cb = _cloud_bark()
    shard = tmp_path / "shards" / "T_01"
    shard.mkdir(parents=True)
    (shard / "key.json").write_text(json.dumps({"T:a0:z0": {"options": ["A", "B"], "case": "T", "rev": "r1"}}))
    keys = cb.load_keys(tmp_path)
    row = cb.normalise({"id": "T:a0:z0", "choice": "2", "confidence": 0.9}, keys)
    assert row["choice"] == "B" and row["rev"] == "r1"


def test_bark_tasks_carry_the_boundary_revision(tmp_path):
    from typer.testing import CliRunner

    from wood_seg.annotation.bark.commands import rev_of
    from wood_seg.annotation.cli import app

    case_dir = phantom_case(tmp_path)
    runner = CliRunner()
    runner.invoke(app, ["bark", "--only", "T", "--cases-root", str(case_dir.parent)])
    dispute_sectors(case_dir, 2)
    runner.invoke(app, ["bark-tasks", "--cases-root", str(case_dir.parent), "--gold-root", str(tmp_path / "x"),
                        "--out", str(tmp_path / "q")])
    tasks = json.loads((tmp_path / "q" / "tasks.json").read_text())["tasks"]
    rev = rev_of(case_dir / "bark")
    assert tasks and all(t["rev"] == rev for t in tasks) and len(rev) == 12


def test_shards_are_per_log_and_bounded():
    cb = _cloud_bark()
    tasks = {f"L{c}:a{i}:z0": {"id": f"L{c}:a{i}:z0", "case": f"L{c}"} for c in (1, 2) for i in range(7)}
    shards = cb.build_shards(tasks, size=5)
    assert sorted(shards) == ["L1_01", "L1_02", "L2_01", "L2_02"]
    assert all(len(v) <= 5 and len({t["case"] for t in v}) == 1 for v in shards.values())
