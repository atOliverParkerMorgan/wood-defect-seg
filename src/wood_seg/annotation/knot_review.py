"""The user's per-log knot review: apply the near-bark knot step to a log, or leave it as it is.

A log the user has not decided gets the proposal (apply), and a decision made on an earlier revision of
the step stands until the user decides on the current one (the user, 2026-10-13). A ruling
(configs/rulings/knot.json, the review of 2026-10-19) comes between the two: it replaces a decision made on an
earlier revision, and a decision on the current revision replaces it."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

HUMAN = Path("data/annotation/human_knot")
RULINGS = Path(__file__).resolve().parents[3] / "configs" / "rulings" / "knot.json"   # with the code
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


def read_rulings(path: Path = RULINGS) -> dict:
    """{case: "apply" | "leave"} from a rulings file; {} if it does not exist."""
    p = Path(path)
    if not p.exists():
        return {}
    logs = json.loads(p.read_text()).get("logs", {})
    return {c: v["state"] for c, v in logs.items() if v.get("state") in STATES}


def ruling_params(case: str, path: Path = RULINGS) -> dict:
    """The knot step's parameters for *case*: PARAMS with a ruling's "params" over them (review 2: an 8 mm band zone on
    the four logs with the bright stripe under the bark)."""
    from wood_seg.annotation.knot import PARAMS

    p = Path(path)
    logs = json.loads(p.read_text()).get("logs", {}) if p.exists() else {}
    return {**PARAMS, **(logs.get(case, {}).get("params") or {})}


def effective(docs: List[dict], case: str, rev: str, rulings: Optional[dict] = None) -> str:
    """What `apply` does with *case*: the decision on this revision, else a ruling, else the latest decision on an
    earlier revision (the user, 2026-10-13: earlier exports stand), else the proposal, apply (not reviewed means
    proposed)."""
    return state(docs, case, rev) or (rulings or {}).get(case) or previous(docs, case) or "apply"
