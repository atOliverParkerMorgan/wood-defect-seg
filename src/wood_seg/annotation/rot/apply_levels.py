"""Step 1b of the final labels: each rot object gets its chosen level.

Runs after the component decisions and before the bark layer. Voxels of the chosen level become rot
where the label is wood, knot or rot, and also crack when the levels follow Q3 (stage 2: the stored
voters' old rule turned rot touching a crack into crack). Rot voxels of the object outside the chosen level fall back to
the other model's label where only one model said rot, otherwise to the object's shell class (knot or
wood). Protected voxels (insect damage, and every component you decided, except rot you kept) are
never changed.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from wood_seg.annotation.components import bbox_slices
from wood_seg.annotation.rot.levels import CODES, KNOT, ROT

WOOD, BACKGROUND, CRACK, INSECT = 1, 0, 5, 6
GROW_INTO = (WOOD, KNOT, ROT)
FALLBACKS = (WOOD, KNOT, CRACK, BACKGROUND)


def apply_levels(final: np.ndarray, voters: Sequence[np.ndarray], levels: np.ndarray, lab: np.ndarray,
                 records: List[dict], choice: Dict[str, str], protected=None,
                 grow_into: Sequence[int] = GROW_INTO) -> np.ndarray:
    out = final.copy()
    for r in records:
        c = choice.get(r["id"])
        if c is None:
            continue
        sl = bbox_slices(r)
        m = lab[sl] == r["k"]
        lv = levels[sl]
        keep = 0 if c == "not rot" else CODES[c]
        want = m & (lv >= 1) & (lv <= keep)
        view = out[sl]
        free = ~protected[sl] if protected is not None else np.ones(m.shape, bool)
        view[want & free & np.isin(view, grow_into)] = ROT
        drop = m & ~want & free & (view == ROT)
        if drop.any():
            a, b = voters[0][sl], voters[1][sl]
            fb = np.where(a == ROT, b, a)
            shell = KNOT if r["shell"].get("knot", 0) >= r["shell"].get("wood", 0) else WOOD
            fb = np.where(fb == ROT, shell, fb)
            fb = np.where(np.isin(fb, FALLBACKS), fb, WOOD)
            if "outside_log" in r.get("kinds", ()):
                fb = np.full(fb.shape, BACKGROUND, fb.dtype)
            view[drop] = fb[drop]
    return out


def component_overrides(records: List[dict], lab: np.ndarray, comp_labels: Dict[int, np.ndarray],
                        human: Dict[str, dict], case: str) -> Tuple[Dict[str, str], np.ndarray]:
    """From your component decisions (``<log>|<cls>|<k>``): objects mostly inside rot you deleted are
    not rot; objects mostly inside rot you kept follow the log level even when proposed not rot. The
    mask protects every decided component except kept rot."""
    protected = np.zeros(lab.shape, bool)
    deleted = np.zeros(lab.shape, bool)
    kept = np.zeros(lab.shape, bool)
    for cid, d in human.items():
        parts = cid.split("|")
        if len(parts) != 3 or parts[0] != case or int(parts[1]) not in comp_labels:
            continue
        cls, k = int(parts[1]), int(parts[2])
        comp = comp_labels[cls] == k
        if cls == ROT and d.get("decision") == "keep":
            kept |= comp
            continue
        if cls == ROT and d.get("decision") == "delete":
            deleted |= comp
        protected |= comp
    over: Dict[str, str] = {}
    for r in records:
        sl = bbox_slices(r)
        m = lab[sl] == r["k"]
        n = int(m.sum())
        if n and 2 * int((deleted[sl] & m).sum()) >= n:
            over[r["id"]] = "not rot"
        elif n and 2 * int((kept[sl] & m).sum()) >= n:
            over[r["id"]] = "log"
    return over, protected


def deleted_by_default(records: List[dict], lab: np.ndarray, comp_rot: np.ndarray, decisions: Dict[str, dict],
                       case: str) -> set:
    """Objects with at least half their voxels in rot components the filter, an agent or the size limit
    deleted (not you: yours are `component_overrides`). They are proposed not rot."""
    gone = [int(cid.split("|")[2]) for cid, d in decisions.items()
            if cid.startswith(f"{case}|3|") and d.get("decision") == "delete" and d.get("source") != "human"]
    if not gone:
        return set()
    mask = np.isin(comp_rot, gone)
    out = set()
    for r in records:
        sl = bbox_slices(r)
        m = lab[sl] == r["k"]
        n = int(m.sum())
        if n and 2 * int((mask[sl] & m).sum()) >= n:
            out.add(r["id"])
    return out
