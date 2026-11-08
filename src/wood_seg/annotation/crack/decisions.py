"""Decisions from the crack review page, bound to a revision of each log's redrawn cracks."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from wood_seg.annotation.common import read_exports


def read_docs(human_dir: Path) -> List[dict]:
    """Crack review exports in *human_dir*, oldest export first; unreadable files are skipped."""
    return read_exports(human_dir, "crack", skip_unreadable=True)


def log_decisions(docs: List[dict], case: str, rev: str) -> Dict[str, object]:
    """The user's decisions on *case* for revision *rev*: later exports win; exports made on another revision
    of this log are ignored (its candidates and lines were different)."""
    out = {"status": "open", "note": "", "candidates": {}, "reversal": "accept"}
    for d in docs:
        seen = (d.get("revs") or {}).get(case)
        if seen and seen != rev:
            continue
        logs = d.get("logs") or {}
        if case in logs:
            out["status"] = logs[case]
        notes = d.get("notes") or {}
        if notes.get(case):
            out["note"] = notes[case]
        for cid, v in (d.get("candidates") or {}).items():
            if cid.startswith(f"{case}:") and v in ("keep", "delete"):
                out["candidates"][cid] = v
        rv = (d.get("reversals") or {}).get(case)
        if rv in ("accept", "reject"):
            out["reversal"] = rv
    return out
