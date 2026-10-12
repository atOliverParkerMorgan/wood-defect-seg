"""The user's per-log knot review: apply the near-bark knot step to a log, or leave it as it is."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

HUMAN = Path("data/annotation/human_knot")
STATES = ("apply", "leave")


def read_docs(human: Path) -> List[dict]:
    """Exported knot review files, oldest export first."""
    docs = []
    for p in sorted(Path(human).glob("*.json")) if Path(human).is_dir() else []:
        d = json.loads(p.read_text())
        if d.get("kind") == "knot":
            docs.append(d)
    return sorted(docs, key=lambda d: str(d.get("exported_at", "")))


def state(docs: List[dict], case: str, rev: str) -> Optional[str]:
    """The latest decision on *case* made on revision *rev*; one made on another revision does not count."""
    out = None
    for d in docs:
        if (d.get("revs") or {}).get(case) != rev:
            continue
        s = (d.get("logs") or {}).get(case)
        if s in STATES:
            out = s
    return out


def previous(docs: List[dict], case: str) -> Optional[str]:
    """The latest decision on *case* on any revision: proposed again when the step changes, never applied."""
    out = None
    for d in docs:
        s = (d.get("logs") or {}).get(case)
        if s in STATES:
            out = s
    return out
