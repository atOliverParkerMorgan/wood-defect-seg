"""Which level each rot object gets: your object choice > your log level > the proposal.

Review exports (``kind: "rot"``) hold ``revs`` {case: revision of its objects.json}, ``levels``
{log: core|wide|soft}, ``objects`` {object id: core|wide|soft|not rot|log} and ``logs``
{log: approved|open}. Log levels are names and hold across revisions. An object choice made on an
older revision moves to the object that now holds most of that object's sample voxels (the older
``objects.json`` is kept as ``rot/history/<rev>.json``). Where older objects merged into one, the
choice covering most of their volume wins, and only when the older objects with a choice cover at least COVER of the
new object's wide volume: a small fragment's choice does not decide the much bigger object it merged into (review 2,
2026-10-25: a 0.2 cm3 fragment's "not rot" had made DUB_15's 27 cm3 decayed-knot cavity crack).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from wood_seg.annotation.rot.levels import CHOICES, propose_object

HUMAN = Path("data/annotation/human_rot")
LEVELS = ("core", "wide", "soft")
COVER = 0.5


def log_of(case: str) -> str:
    return case.rsplit("_part", 1)[0] if "_part" in case else case


def rev_of(rot_dir: Path) -> str:
    return hashlib.sha1((Path(rot_dir) / "objects.json").read_bytes()).hexdigest()[:12]


def read_human_docs(human: Path = HUMAN) -> List[dict]:
    docs = []
    for p in sorted(Path(human).glob("*.json")) if Path(human).is_dir() else []:
        d = json.loads(p.read_text())
        if d.get("kind") == "rot":
            docs.append(d)
    return sorted(docs, key=lambda d: str(d.get("exported_at", "")))


def log_level(docs: List[dict], log: str, proposed: str) -> str:
    out = proposed
    for d in sorted(docs, key=lambda d: str(d.get("exported_at", ""))):
        v = (d.get("levels") or {}).get(log)
        if v in LEVELS:
            out = v
    return out


def object_choices(case: str, docs: List[dict], rev: str, lab: Optional[np.ndarray] = None,
                   history: Optional[Path] = None, new_wide: Optional[Dict[str, float]] = None) -> Dict[str, str]:
    """Your object choices for this revision of *case*, with older revisions' choices carried over (to objects they
    cover at least COVER of, by wide volume, when *new_wide* gives the current objects' wide volumes)."""
    out: Dict[str, str] = {}
    for d in sorted(docs, key=lambda d: str(d.get("exported_at", ""))):
        seen = (d.get("revs") or {}).get(case)
        mine = {oid: c for oid, c in (d.get("objects") or {}).items()
                if oid.startswith(case + ":") and c in CHOICES + ("log",)}
        if not mine:
            continue
        if seen is None or seen == rev:
            out.update(mine)
            continue
        old = Path(history) / f"{seen}.json" if history is not None else None
        if lab is None or old is None or not old.exists():
            continue
        old_recs = {r["id"]: r for r in json.loads(old.read_text())}
        moved: Dict[str, Dict[str, float]] = {}                # new id -> choice -> old wide volume
        for oid, c in mine.items():
            r = old_recs.get(oid)
            if not r or not r.get("samples"):
                continue
            ks = lab[np.unravel_index(np.asarray(r["samples"]), lab.shape)]
            ks = ks[ks > 0]
            if 2 * ks.size >= len(r["samples"]):
                nid = f"{case}:r{int(np.bincount(ks).argmax())}"
                w = moved.setdefault(nid, {})
                w[c] = w.get(c, 0.0) + float(r.get("vol_mm3", {}).get("wide", 1.0))
        for nid, w in moved.items():                           # merged objects: the choice of most volume
            if new_wide is not None and sum(w.values()) < COVER * float(new_wide.get(nid, 0.0)):
                continue
            out[nid] = max(sorted(w), key=lambda c: w[c])
    return out


def resolve(records: List[dict], log_lvl: str, user: Dict[str, str], overrides: Dict[str, str]) -> Dict[str, str]:
    """Object id -> core|wide|soft|not rot. "soft" without probability maps means wide."""
    out = {}
    for r in records:
        c = user.get(r["id"]) or overrides.get(r["id"]) or propose_object(r, log_lvl)
        if c == "log":
            c = log_lvl
        if c == "soft" and "soft" not in r["vol_mm3"]:
            c = "wide"
        out[r["id"]] = c
    return out
