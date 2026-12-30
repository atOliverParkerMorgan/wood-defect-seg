"""Claude's manual edits: exact, explicit corrections from the review of the logs, one reason each.

The author's pins are read by their class because a hand drawing is approximate (`pins.paint`). These edits are not
drawn by hand: each says exactly which voxels change, from which classes to which, and why, and nothing else moves.
They live in configs/edits.json ({"edits": [edit, ...]}) and run after every rule and after the author's pins
(`cli._background_step`), never on a voxel a pin set (*keep*), so an author's drawing always wins over them and a dry
run on the released labels (scripts/review2/r9/edits_dry.py) is what the rebuild does.

Coordinates are the volume's axes 0, 1, 2 with the log along axis 2, as on the pin page (x, y, z). Every edit has an
"id", a "case", an "op", "to" (a class name or id), "from" (the classes it may change; default all tissue classes:
wood, knot, rot, bark, crack, insect), an optional CT window "ct": [lo, hi] (only voxels inside it change) and "why".

- "component": the connected piece of "from" voxels (6- or 26-connected, "conn") that holds "point" [x, y, z],
  within "box" if given ([[x0, x1], [y0, y1], [z0, z1]], ends inclusive). Skipped when it would change more than
  "max_cm3" (default 5; voxels already of the class "to" do not count), so a wrong point cannot flood a log. "fill_holes": true also takes the "from" voxels the piece
  encloses on each slice, together with the voxels already of the class "to", in holes of at most "hole_mm2" (default HOLE_MM2: single voxels outside the CT window inside
  a decayed pocket, not the sound core a crescent-shaped pocket wraps around: DUB_35, 10.6 -> 35 cm3 unbounded).
- "box": every "from" voxel in "box".
- "area": a closed outline per frame, "frames": [{"z": z, "pts": [[x, y], ...]}, ...]: on a frame its even-odd
  inside (`pins.area`, as the page fills a drawing); between two frames at most "bridge" slices apart (default 40)
  the outline interpolated from the two (signed distances blended by position); "z_pad" more slices beyond the first
  and last frame (default 0). Restricted, as every op, to "from" and "ct".

- "voxels" (round 12, 2026-12-17): an exact list of voxels, "file" (an .npz beside this file under configs/, or an
  absolute path) with arrays x, y, z, "to" (the class per voxel) and "was" (its class in the build the list was made on).
  A voxel changes only while it still has its "was" class; one the build now gives another class is counted as "stale"
  and left alone, so a list made on one build cannot write over what a later rule decided. "from" and "ct" still apply.

Stages: an edit without "stage" runs where the module doc above says, never on a pinned voxel. An edit with
"stage": "final" runs later, after the clean-up that follows the pins and before the author's own Slicer edits
(`cli._background_step`), and may change a voxel a pin set: only for a correction the author asked for after drawing
that pin, quoted in its "asked" field (DUB_36 round 12: "the middle part should be basically all rot not crack" over
the star fissure #139 drew as Crack). `load(case, stage="final")` returns these; the default returns the others.

Label 7 (the scan ends) is never changed. Each edit's record says how many voxels it changed, from which classes, and
why it was skipped if it was. Edits whose id is in the file's "undone" list (the author's Undo on the review page,
copied there before a rebuild) are not applied.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

NAMES = {"Background": 0, "Healthy wood": 1, "Knot": 2, "Rot": 3, "Bark": 4, "Crack": 5, "Insect damage": 6,
         "Insect": 6}
TISSUE = (1, 2, 3, 4, 5, 6)
MAX_CM3 = 5.0
BRIDGE = 40
HOLE_MM2 = 20.0
EDITS = Path(__file__).resolve().parents[3] / "configs" / "edits.json"


def _cls(v) -> int:
    return int(v) if isinstance(v, (int, np.integer)) or str(v).isdigit() else NAMES[str(v)]


def load(case: str, path: Path = EDITS, stage: Optional[str] = None) -> List[dict]:
    """The edits of *case* of *stage* (None: those without a stage), in file order, without those the author undid (the
    file's "undone" ids)."""
    p = Path(path)
    if not p.exists():
        return []
    doc = json.loads(p.read_text())
    undone = set(doc.get("undone", []))
    return [e for e in doc.get("edits", []) if e.get("case") == case and e.get("id") not in undone
            and e.get("stage") == stage]


def _voxel_file(e: dict) -> Path:
    f = Path(e["file"])
    return f if f.is_absolute() else EDITS.parent / f


def _apply_voxels(labels: np.ndarray, ct: Optional[np.ndarray], e: dict, keep: Optional[np.ndarray],
                  rec: dict) -> dict:
    with np.load(_voxel_file(e)) as d:
        x, y, z = (d[k].astype(np.int64) for k in ("x", "y", "z"))
        to = d["to"].astype(np.uint8) if "to" in d.files else np.full(x.size, _cls(e["to"]), np.uint8)
        was = d["was"].astype(np.uint8) if "was" in d.files else None
    ok = (x < labels.shape[0]) & (y < labels.shape[1]) & (z < labels.shape[2])
    x, y, z, to = x[ok], y[ok], z[ok], to[ok]
    if was is not None:
        was = was[ok]
    cur = labels[x, y, z]
    frm = tuple(_cls(c) for c in e.get("from", range(0, 7)))
    sel = (cur != 7) & (cur != to) & np.isin(cur, frm)
    if was is not None:
        rec["stale"] = int((sel & (cur != was)).sum())
        sel &= cur == was
    if e.get("ct") is not None and ct is not None:
        lo, hi = e["ct"]
        v = np.asarray(ct[x, y, z], np.float32)
        sel &= (v >= float(lo)) & (v <= float(hi))
    if keep is not None:
        sel &= ~np.asarray(keep[x, y, z], bool)
    if sel.any():
        cl, n = np.unique(cur[sel], return_counts=True)
        rec["from"] = {int(c): int(k) for c, k in zip(cl, n)}
        rec["voxels"] = int(sel.sum())
        tl, tn = np.unique(to[sel], return_counts=True)
        rec["to"] = {int(c): int(k) for c, k in zip(tl, tn)} if tl.size > 1 else int(tl[0])
        labels[x[sel], y[sel], z[sel]] = to[sel]
    return rec


def _box(e: dict, shape) -> Tuple[slice, ...]:
    b = e.get("box")
    if not b:
        return tuple(slice(0, n) for n in shape)
    return tuple(slice(max(int(lo), 0), min(int(hi) + 1, n)) for (lo, hi), n in zip(b, shape))


def _polygon(pts: Sequence[Sequence[int]], shape2: Tuple[int, int]) -> np.ndarray:
    from wood_seg.annotation.pins import area

    v = np.asarray(pts, float).reshape(-1, 2)
    dense = []
    for a, b in zip(v, np.roll(v, -1, axis=0)):          # the corners joined voxel by voxel, as the page's paths are
        n = int(max(abs(b - a).max(), 1))
        dense += np.rint(a + (b - a) * (np.arange(n) / n)[:, None]).astype(int).tolist()
    xs, ys = area(dense)
    m = np.zeros(shape2, bool)
    ok = (xs >= 0) & (ys >= 0) & (xs < shape2[0]) & (ys < shape2[1])
    m[xs[ok], ys[ok]] = True
    return m


def _sdist(m: np.ndarray) -> np.ndarray:
    """Signed distance: positive inside, negative outside (voxels)."""
    if not m.any():
        return np.full(m.shape, -1e6, np.float32)
    return (ndi.distance_transform_edt(m) - ndi.distance_transform_edt(~m)).astype(np.float32)


def area_mask(e: dict, shape) -> Tuple[Tuple[slice, ...], np.ndarray]:
    """(box, mask in the box) of an "area" edit (module doc)."""
    frames = sorted(e["frames"], key=lambda f: int(f["z"]))
    pad = int(e.get("z_pad", 0))
    bridge = int(e.get("bridge", BRIDGE))
    xy = np.concatenate([np.asarray(f["pts"], int).reshape(-1, 2) for f in frames])
    m = 3
    bx = slice(max(int(xy[:, 0].min()) - m, 0), min(int(xy[:, 0].max()) + m + 1, shape[0]))
    by = slice(max(int(xy[:, 1].min()) - m, 0), min(int(xy[:, 1].max()) + m + 1, shape[1]))
    z0 = max(int(frames[0]["z"]) - pad, 0)
    z1 = min(int(frames[-1]["z"]) + pad + 1, shape[2])
    sh2 = (bx.stop - bx.start, by.stop - by.start)
    polys = []
    for f in frames:
        pts = np.asarray(f["pts"], int).reshape(-1, 2) - [bx.start, by.start]
        polys.append((int(f["z"]), _polygon(pts.tolist(), sh2)))
    M = np.zeros(sh2 + (z1 - z0,), bool)
    for z, P in polys:
        for k in range(max(z - pad, z0), min(z + pad + 1, z1)):
            M[:, :, k - z0] |= P
    for (za, Pa), (zb, Pb) in zip(polys[:-1], polys[1:]):
        if zb - za > bridge or zb - za < 2:
            continue
        da, db = _sdist(Pa), _sdist(Pb)
        for z in range(za + 1, zb):
            t = (z - za) / (zb - za)
            if z0 <= z < z1:
                M[:, :, z - z0] |= ((1 - t) * da + t * db) > 0
    return (bx, by, slice(z0, z1)), M


def _window(e: dict, ct: Optional[np.ndarray], b) -> Optional[np.ndarray]:
    if e.get("ct") is None or ct is None:
        return None
    lo, hi = e["ct"]
    C = np.asarray(ct[b], np.float32)
    return (C >= float(lo)) & (C <= float(hi))


def apply_one(labels: np.ndarray, ct: Optional[np.ndarray], e: dict, zooms: Sequence[float],
              keep: Optional[np.ndarray] = None) -> dict:
    """Apply edit *e* to *labels* in place, never on *keep*; its record."""
    if e["op"] == "voxels":
        return _apply_voxels(labels, ct, e, keep, {"id": e.get("id"), "op": "voxels", "to": e.get("to"), "voxels": 0,
                                                    "from": {}, "skipped": None, "stale": 0})
    to = _cls(e["to"])
    frm = tuple(_cls(c) for c in e.get("from", TISSUE))
    rec = {"id": e.get("id"), "op": e["op"], "to": to, "voxels": 0, "from": {}, "skipped": None}
    vox_cm3 = float(np.prod(zooms)) / 1e3
    if e["op"] == "area":
        zs = [int(f["z"]) for f in e.get("frames", [])]
        pad = int(e.get("z_pad", 0))
        if not zs or max(zs) + pad < 0 or min(zs) - pad >= labels.shape[2]:
            rec["skipped"] = "frames outside the volume"
            return rec
        b, M = area_mask(e, labels.shape)
        if not M.size:
            rec["skipped"] = "empty area"
            return rec
    elif e["op"] in ("box", "component"):
        b = _box(e, labels.shape)
        M = np.ones(tuple(s.stop - s.start for s in b), bool)
    else:
        rec["skipped"] = f"unknown op {e['op']}"
        return rec
    L = labels[b]
    cand = M & np.isin(L, frm) & (L != 7)
    w = _window(e, ct, b)
    if w is not None:
        cand &= w
    if e["op"] == "component":
        p = [int(v) - s.start for v, s in zip(e["point"], b)]
        if not all(0 <= q < n for q, n in zip(p, cand.shape)) or not cand[tuple(p)]:
            rec["skipped"] = "point not on a 'from' voxel"
            return rec
        st = ndi.generate_binary_structure(3, 3 if int(e.get("conn", 26)) == 26 else 1)
        lab, _ = ndi.label(cand, st)
        cand = lab == lab[tuple(p)]
        if e.get("fill_holes"):
            ok = np.isin(L, frm) & (L != 7)
            max_px = float(e.get("hole_mm2", HOLE_MM2)) / float(zooms[0] * zooms[1])
            for k in np.nonzero(cand.any(axis=(0, 1)))[0]:
                c2 = cand[:, :, k]
                wall = c2 | (L[:, :, k] == to)                 # a hole closed by the edit and the class it joins
                holes = ndi.binary_fill_holes(wall) & ~wall
                hl, nh = ndi.label(holes)
                if nh:
                    small = np.bincount(hl.ravel(), minlength=nh + 1) <= max_px
                    small[0] = False
                    cand[:, :, k] |= small[hl] & ok[:, :, k]
        cap = float(e.get("max_cm3", MAX_CM3))
        would = float((cand & (L != to)).sum()) * vox_cm3
        if would > cap:
            rec["skipped"] = f"component would change {would:.2f} cm3 > max_cm3 {cap}"
            return rec
    ch = cand & (L != to)
    if keep is not None:
        ch &= ~np.asarray(keep[b], bool)
    if ch.any():
        cl, n = np.unique(L[ch], return_counts=True)
        rec["from"] = {int(c): int(k) for c, k in zip(cl, n)}
        rec["voxels"] = int(ch.sum())
        L[ch] = to
        labels[b] = L
    return rec


def apply(labels: np.ndarray, ct: Optional[np.ndarray], edits: List[dict], zooms: Sequence[float],
          keep: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[dict]]:
    """The labels with *edits* applied in order (module doc), never on *keep* (the voxels the pins set), and a record
    per edit."""
    out = labels.copy()
    recs = [apply_one(out, ct, e, zooms, keep) for e in edits]
    return out, recs
