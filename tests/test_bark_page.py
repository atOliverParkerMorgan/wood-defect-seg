"""The user's bark review page."""
import json

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")

from bark_phantom import dispute_sectors as _dispute, phantom_case  # noqa: E402
from wood_seg.annotation.bark.layer import choose  # noqa: E402


def test_report_lists_sectors_without_agent_decision(tmp_path):
    from typer.testing import CliRunner

    from wood_seg.annotation.cli import app

    case_dir = phantom_case(tmp_path)
    runner = CliRunner()
    assert runner.invoke(app, ["bark", "--only", "T", "--cases-root", str(case_dir.parent)]).exit_code == 0
    disputed = _dispute(case_dir, 3)
    q = tmp_path / "queue"
    q.mkdir()
    (q / "agent_bark.jsonl").write_text(json.dumps({"id": disputed[0]["id"], "choice": "A", "confidence": 0.9}) + "\n")
    r = runner.invoke(app, ["bark-report", "--cases-root", str(case_dir.parent), "--gold-root", str(tmp_path / "none"),
                            "--out", str(tmp_path / "rv"), "--queue", str(q), "--human", str(tmp_path / "human")])
    assert r.exit_code == 0, r.output
    page = json.loads((tmp_path / "rv" / "tasks.js").read_text()[len("window.BARK = "):].rstrip().rstrip(";"))
    log = page["logs"][0]
    ids = {s["id"] for s in log["sectors"]}
    assert disputed[0]["id"] not in ids and ids == {s["id"] for s in disputed[1:]}
    assert all((tmp_path / "rv" / s["image"]).exists() for s in log["sectors"])
    assert (tmp_path / "rv" / log["map"]).exists() and (tmp_path / "rv" / log["overview"]).exists()
    assert (tmp_path / "rv" / log["strips"]).exists() and log["proposed"] in ("D", "A") and log["default"] == log["proposed"]
    assert log["status"] == "open" and (tmp_path / "rv" / "index.html").exists()


def test_page_export_format_is_read_by_choose():
    doc = {"kind": "bark", "exported_at": "2026-10-09T10:00:00Z", "logs": {"T": "approved"},
           "sectors": {"T:a0:z0": "no bark"}}
    assert choose([{"id": "T:a0:z0", "options": ["D", "B"]}], [], [doc]) == {"T:a0:z0": "no bark"}


def test_report_shows_unapplied_agent_choice_and_correct_instructions(tmp_path):
    from typer.testing import CliRunner

    from wood_seg.annotation.cli import app

    case_dir = phantom_case(tmp_path)
    runner = CliRunner()
    runner.invoke(app, ["bark", "--only", "T", "--cases-root", str(case_dir.parent)])
    disputed = _dispute(case_dir, 2)
    q = tmp_path / "queue"
    q.mkdir()
    (q / "agent_bark.jsonl").write_text(json.dumps({"id": disputed[0]["id"], "choice": "B", "confidence": 0.5}) + "\n")
    r = runner.invoke(app, ["bark-report", "--cases-root", str(case_dir.parent), "--gold-root", str(tmp_path / "none"),
                            "--out", str(tmp_path / "rv"), "--queue", str(q), "--human", str(tmp_path / "human")])
    assert r.exit_code == 0, r.output
    page = json.loads((tmp_path / "rv" / "tasks.js").read_text()[len("window.BARK = "):].rstrip().rstrip(";"))
    first = next(s for s in page["logs"][0]["sectors"] if s["id"] == disputed[0]["id"])
    assert "not applied" in first["agent"] and page["logs"][0]["rev"]
    html = (tmp_path / "rv" / "index.html").read_text()
    assert "a sector left open gets the log's line" in html and "keep the agent's choice" not in html
    assert "revs:" in html and "defaults: defaults" in html


def test_approval_and_saved_page_state_belong_to_one_revision():
    from pathlib import Path

    from wood_seg.annotation.bark.commands import approved

    docs = [{"kind": "bark", "exported_at": "1", "revs": {"T": "old"}, "logs": {"T": "approved"}}]
    assert approved(docs, "T", rev="old") and not approved(docs, "T", rev="new")
    html = (Path(__file__).resolve().parents[1] / "src/wood_seg/annotation/bark/bark_page.html").read_text()
    assert "revKey" in html                                   # browser storage is keyed by the revisions


def test_report_samples_at_most_max_sectors_per_log(tmp_path):
    from typer.testing import CliRunner

    from wood_seg.annotation.cli import app

    case_dir = phantom_case(tmp_path)
    runner = CliRunner()
    runner.invoke(app, ["bark", "--only", "T", "--cases-root", str(case_dir.parent)])
    disputed = _dispute(case_dir, 6)
    r = runner.invoke(app, ["bark-report", "--cases-root", str(case_dir.parent), "--gold-root", str(tmp_path / "none"),
                            "--out", str(tmp_path / "rv"), "--queue", str(tmp_path / "q"), "--human", str(tmp_path / "h"),
                            "--max-sectors", "3"])
    assert r.exit_code == 0, r.output
    page = json.loads((tmp_path / "rv" / "tasks.js").read_text()[len("window.BARK = "):].rstrip().rstrip(";"))
    log = page["logs"][0]
    ids = [s["id"] for s in log["sectors"]]
    assert len(ids) == 3 and set(ids) <= {s["id"] for s in disputed} and log["n_disputed"] == 6
    assert ids[0] == disputed[0]["id"] and ids[-1] == disputed[-1]["id"]        # spread over the log
