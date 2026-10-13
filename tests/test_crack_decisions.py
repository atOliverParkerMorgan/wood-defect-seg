"""Review decisions on the crack page are bound to a revision of the redrawn cracks."""
import json

from wood_seg.annotation.crack.decisions import log_decisions, read_docs


def test_log_decisions_latest_export_wins_and_other_revs_are_ignored(tmp_path):
    docs = [
        {"kind": "crack", "exported_at": "2026-10-12T10:00", "revs": {"L": "r1"}, "logs": {"L": "flagged"},
         "notes": {"L": "old"}, "candidates": {"L:1": "keep"}, "reversals": {"L": "reject"}},
        {"kind": "crack", "exported_at": "2026-10-12T11:00", "revs": {"L": "r1"}, "logs": {"L": "approved"},
         "candidates": {"L:2": "keep"}},
        {"kind": "crack", "exported_at": "2026-10-12T12:00", "revs": {"L": "r0"}, "logs": {"L": "flagged"},
         "candidates": {"L:3": "keep"}},
        {"kind": "bark", "exported_at": "2026-10-12T13:00", "logs": {"L": "flagged"}},
    ]
    for i, d in enumerate(docs):
        (tmp_path / f"d{i}.json").write_text(json.dumps(d))
    got = log_decisions(read_docs(tmp_path), "L", "r1")
    assert got == {"status": "approved", "note": "old", "candidates": {"L:1": "keep", "L:2": "keep"}, "reversal": "reject"}
    assert log_decisions(read_docs(tmp_path), "M", "x") == {"status": "open", "note": "", "candidates": {}, "reversal": "accept"}
