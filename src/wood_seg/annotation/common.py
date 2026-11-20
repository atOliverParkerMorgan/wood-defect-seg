"""Small helpers shared by the annotation steps: review exports, file revisions and figures."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Union

PathLike = Union[str, Path]


def read_exports(human_dir: PathLike, kind: str, skip_unreadable: bool = False) -> List[dict]:
    """The review-page exports of one *kind* ("bark", "rot", "crack", "knot") in *human_dir*, oldest export first.

    A missing directory gives []. A file that is not valid JSON raises, unless *skip_unreadable* is set, in which
    case it is skipped."""
    docs = []
    for p in sorted(Path(human_dir).glob("*.json")) if Path(human_dir).is_dir() else []:
        try:
            d = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            if skip_unreadable:
                continue
            raise
        if d.get("kind") == kind:
            docs.append(d)
    return sorted(docs, key=lambda d: str(d.get("exported_at", "")))


def file_rev(path: PathLike) -> str:
    """A file's revision: the first 12 hex digits of its SHA-1. Review decisions count only for the revision they
    were made on."""
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]


def pyplot():
    """``matplotlib.pyplot`` on the non-interactive Agg backend (cluster jobs have no display)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt
