"""The author's own label edits, painted in 3D Slicer (``scripts/slicer_edit.sh``), kept as exact per-voxel classes.

Each log has one store, ``data/annotation/slicer_edits/<case>.npz``, with a readable summary beside it
(``<case>.json``): every voxel the author changed, the class they gave it ("to") and the release's class there
before their first change ("was"). Coordinates are the volume's voxel indices x, y, z, the order of the release's
seg.nrrd and NIfTI and of the build's arrays (the log along axis 2), as in configs/edits.json and the pins.

These are the author's exact word, not drawings to be read: the build applies them last (``cli._background_step``,
after the pins, Claude's edits and the clean-up after the pins), so no rule changes them, and a store holds every
edit made on that log whatever the release it was made on. The editor opens the release with the store applied, so
a release built with the edits already looks the same. Label 7 (the partial scan at the log's ends) is never changed
and never given.

The store is written only by the editor (``slicer/edit_labels.py``, through ``record`` and ``save``); this module
needs only numpy and scipy, so it runs in Slicer's own Python and in the build. Slicer holds a volume as k, j, i
(z, y, x): ``record``, ``apply_kji`` and ``piece`` take arrays in that order, ``apply`` (the build) in x, y, z.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

STORE = Path(os.environ.get("WOODSEG_SLICER_EDITS", "data/annotation/slicer_edits"))
AIR = 8                 # the editor's "Background (air)" segment; stored as 0
IGNORE = 7              # the partial scan at the log's ends
NAMES = {0: "Background", 1: "Healthy wood", 2: "Knot", 3: "Rot", 4: "Bark", 5: "Crack", 6: "Insect damage",
         7: "Ignore (partial scan)", AIR: "Background"}
BLOCK_MM = 4.0          # edits closer than about this form one region in the list of changes
START_MM = 25.0         # half the first box a piece is looked for in; grown while the piece reaches its faces


@dataclass
class Store:
    shape: Tuple[int, int, int]                              # x, y, z of the volume the edits index
    xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int64))
    to: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    was: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    sessions: List[dict] = field(default_factory=list)
    release: str = ""

    def __len__(self) -> int:
        return int(self.to.size)

    def flat_kji(self) -> np.ndarray:
        """The entries as flat indices into a k, j, i (z, y, x) array of the volume."""
        x, y, z = self.xyz.T
        return np.ravel_multi_index((z, y, x), self.shape[::-1]).astype(np.int64)


class TooLarge(Exception):
    """The clicked piece holds more voxels than allowed."""

    def __init__(self, voxels: int):
        super().__init__(f"the piece has at least {voxels} voxels")
        self.voxels = int(voxels)


def empty(shape_xyz: Sequence[int], release: str = "") -> Store:
    return Store(shape=tuple(int(n) for n in shape_xyz), release=release)


def _paths(case: str, root) -> Tuple[Path, Path]:
    root = Path(root if root is not None else STORE)
    return root / f"{case}.npz", root / f"{case}.json"


def load(case: str, root=None) -> Optional[Store]:
    """The store of *case*, or None if the author never edited it."""
    npz, _ = _paths(case, root)
    if not npz.exists():
        return None
    with np.load(npz, allow_pickle=False) as d:
        meta = json.loads(str(d["meta"]))
        xyz = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.int64) if d["x"].size else np.zeros((0, 3), np.int64)
        return Store(shape=tuple(int(n) for n in d["shape"]), xyz=xyz, to=d["to"].astype(np.uint8),
                     was=d["was"].astype(np.uint8), sessions=meta.get("sessions", []),
                     release=meta.get("release", ""))


def save(case: str, store: Store, root=None, spacing: Optional[Sequence[float]] = None) -> Path:
    """Write the store (and its summary, with regions when *spacing*, x y z mm, is given); returns the .npz path."""
    npz, js = _paths(case, root)
    npz.parent.mkdir(parents=True, exist_ok=True)
    meta = json.dumps({"release": store.release, "sessions": store.sessions})
    tmp = npz.with_name(npz.name + ".tmp.npz")
    np.savez_compressed(tmp, x=store.xyz[:, 0].astype(np.uint16), y=store.xyz[:, 1].astype(np.uint16),
                        z=store.xyz[:, 2].astype(np.uint16), to=store.to, was=store.was,
                        shape=np.asarray(store.shape, np.int32), meta=np.asarray(meta))
    tmp.replace(npz)
    doc = summary(case, store, spacing)
    tmp = js.with_name(js.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(js)
    return npz


def summary(case: str, store: Store, spacing: Optional[Sequence[float]] = None) -> dict:
    pairs: Dict[Tuple[int, int], int] = {}
    for w, t in zip(store.was.tolist(), store.to.tolist()):
        pairs[(w, t)] = pairs.get((w, t), 0) + 1
    doc = {"case": case, "shape_xyz": list(store.shape), "release": store.release, "voxels": len(store),
           "changes": [{"from": NAMES[w], "to": NAMES[t], "voxels": n}
                       for (w, t), n in sorted(pairs.items(), key=lambda kv: -kv[1])],
           "sessions": store.sessions,
           "about": "The author's label edits made in 3D Slicer (scripts/slicer_edit.sh), applied last by the build "
                    "(wood_seg.annotation.slicer_edits); voxel lists in the .npz beside this file."}
    if spacing is not None:
        doc["spacing_xyz_mm"] = [float(s) for s in spacing]
        doc["regions"] = [{k: v for k, v in r.items() if k != "entries"} for r in regions(store, spacing)]
    return doc


def record(store: Store, release_kji: np.ndarray, current_kji: np.ndarray, session: Optional[dict] = None
           ) -> Tuple[Store, dict]:
    """The store updated with what the author changed since it was last recorded.

    *release_kji* holds the release's labels and *current_kji* the editor's (k, j, i); the editor opened the release
    with *store* applied (``apply_kji``), so a voxel counts as changed where the editor's class differs from that.
    Air the author painted (AIR) is Background. A change on or to the partial scan (label 7) is not taken: the stats'
    "restore" gives those voxels (k, j, i arrays and their release classes) for the editor to put back."""
    if release_kji.shape != current_kji.shape:
        raise ValueError(f"release {release_kji.shape} and editor {current_kji.shape} labels differ in shape")
    if len(store) and tuple(store.shape[::-1]) != release_kji.shape:
        raise ValueError(f"the store indexes a volume of {store.shape} (x, y, z), the release is "
                         f"{release_kji.shape[::-1]}")
    shape = tuple(int(n) for n in release_kji.shape[::-1])
    rel_flat, cur_flat = release_kji.reshape(-1), current_kji.reshape(-1)
    old = store.flat_kji() if len(store) else np.zeros(0, np.int64)
    order = np.argsort(old, kind="stable")
    old, old_to, old_was = old[order], store.to[order], store.was[order]
    cand = np.union1d(np.flatnonzero(current_kji != release_kji), old)
    cur = cur_flat[cand].copy()
    cur[cur == AIR] = 0
    rel = rel_flat[cand]
    base = rel.copy()
    pos = np.searchsorted(old, cand)
    in_old = (pos < old.size) & (old[np.minimum(pos, max(old.size - 1, 0))] == cand) if old.size else \
        np.zeros(cand.size, bool)
    base[in_old] = old_to[pos[in_old]]
    changed = cur != base
    partial = changed & ((rel == IGNORE) | (cur == IGNORE))
    take = changed & ~partial
    was = rel.copy()
    was[in_old] = old_was[pos[in_old]]
    # the new store: the old entries where nothing changed, the changed voxels with their new class
    keep_old = in_old & ~take
    idx = np.concatenate([cand[keep_old], cand[take]])
    to = np.concatenate([base[keep_old], cur[take]]).astype(np.uint8)
    was_all = np.concatenate([was[keep_old], was[take]]).astype(np.uint8)
    rel_all = np.concatenate([rel[keep_old], rel[take]])
    live = ~((to == was_all) & (to == rel_all))                # painted back to what it was: no edit left there
    idx, to, was_all = idx[live], to[live], was_all[live]
    order = np.argsort(idx, kind="stable")
    idx, to, was_all = idx[order], to[order], was_all[order]
    z, y, x = np.unravel_index(idx, release_kji.shape)
    n = int(take.sum())
    sessions = list(store.sessions)
    if n:
        s = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "release": store.release, "changed": n}
        s.update(session or {})
        sessions.append(s)
    new = Store(shape=shape, xyz=np.stack([x, y, z], 1).astype(np.int64), to=to, was=was_all,
                sessions=sessions, release=store.release)
    bad = cand[partial]
    return new, {"changed": n, "partial": int(partial.sum()), "voxels": len(new),
                 "restore": (np.unravel_index(bad, release_kji.shape), rel[partial])}


def apply_kji(labels_kji: np.ndarray, store: Store) -> int:
    """Write the store into an editor's labels (k, j, i) in place, never over the partial scan; voxels changed."""
    if not len(store):
        return 0
    if tuple(store.shape[::-1]) != labels_kji.shape:
        raise ValueError(f"the store indexes a volume of {store.shape} (x, y, z), the labels are "
                         f"{labels_kji.shape[::-1]}")
    x, y, z = store.xyz.T
    ok = labels_kji[z, y, x] != IGNORE
    before = labels_kji[z[ok], y[ok], x[ok]]
    labels_kji[z[ok], y[ok], x[ok]] = store.to[ok]
    return int((before != store.to[ok]).sum())


def apply(labels_xyz: np.ndarray, store: Store) -> Tuple[np.ndarray, dict]:
    """The build's step: the author's classes on their voxels (x, y, z), never on the partial scan."""
    if tuple(labels_xyz.shape) != tuple(store.shape):
        return labels_xyz, {"voxels": len(store), "skipped": f"store for {list(store.shape)}, labels "
                                                             f"{list(labels_xyz.shape)}"}
    x, y, z = store.xyz.T
    cur = labels_xyz[x, y, z]
    ok = cur != IGNORE
    changed = int((cur[ok] != store.to[ok]).sum())
    labels_xyz[x[ok], y[ok], z[ok]] = store.to[ok]
    return labels_xyz, {"voxels": len(store), "changed": changed, "partial": int((~ok).sum())}


def drop(store: Store, entries) -> Store:
    """The store without the given entries (indices into its arrays): the author reverted them."""
    keep = np.ones(len(store), bool)
    keep[np.asarray(entries, np.int64)] = False
    return Store(shape=store.shape, xyz=store.xyz[keep], to=store.to[keep], was=store.was[keep],
                 sessions=list(store.sessions), release=store.release)


def regions(store: Store, spacing: Sequence[float], block_mm: float = BLOCK_MM) -> List[dict]:
    """The edits grouped into places (voxels within about *block_mm* of each other), largest first. Each has its
    voxels, cm³, the (from, to, voxels) changes in it, its box and centre (x, y, z voxels), its length along the log
    and "entries" (indices into the store, for a revert)."""
    if not len(store):
        return []
    from scipy import ndimage as ndi

    sp = np.asarray(spacing, float)
    blocks = np.floor(store.xyz * sp / block_mm).astype(np.int64)
    blocks -= blocks.min(0)
    grid = np.zeros(blocks.max(0) + 1, bool)
    grid[tuple(blocks.T)] = True
    lab, n = ndi.label(grid, structure=np.ones((3, 3, 3), bool))
    of = lab[tuple(blocks.T)]
    out = []
    vox_mm3 = float(np.prod(sp))
    for r in range(1, n + 1):
        e = np.flatnonzero(of == r)
        p = store.xyz[e]
        pairs: Dict[Tuple[int, int], int] = {}
        for w, t in zip(store.was[e].tolist(), store.to[e].tolist()):
            pairs[(w, t)] = pairs.get((w, t), 0) + 1
        lo, hi = p.min(0), p.max(0)
        out.append({"voxels": int(e.size), "cm3": round(e.size * vox_mm3 / 1000.0, 3),
                    "changes": [[w, t, c] for (w, t), c in sorted(pairs.items(), key=lambda kv: -kv[1])],
                    "bbox_xyz": [[int(a), int(b)] for a, b in zip(lo, hi)],
                    "centre_xyz": [round(float(c), 1) for c in p.mean(0)],
                    "length_mm": round(float((hi[2] - lo[2] + 1) * sp[2]), 1),
                    "entries": e})
    out.sort(key=lambda r: -r["voxels"])
    for i, r in enumerate(out):
        r["id"] = i + 1
    return out


def region_text(r: dict) -> str:
    """One line for the list of changes, e.g. "Crack → Insect damage: 0.21 cm³, 14 mm along the log"."""
    ch = r["changes"]
    what = f"{NAMES[ch[0][0]]} → {NAMES[ch[0][1]]}" + (f" (+{len(ch) - 1} more)" if len(ch) > 1 else "")
    size = f"{r['cm3']:.2f} cm³" if r["cm3"] >= 0.01 else f"{r['voxels']} voxels"
    return f"{what}: {size}, {r['length_mm']:.0f} mm along the log"


def _same(sub: np.ndarray, value: int) -> np.ndarray:
    if value in (0, AIR):
        return (sub == 0) | (sub == AIR)
    return sub == value


def piece(labels_kji: np.ndarray, kji: Sequence[int], max_voxels: int,
          spacing_kji: Sequence[float] = (0.4, 0.75, 0.75), plane_axis: Optional[int] = None,
          start_mm: float = START_MM) -> Tuple[Tuple[slice, slice, slice], np.ndarray]:
    """The connected piece of the class at voxel *kji* (k, j, i), 26-connected; Background and painted air are one
    class. Returns its box (slices) and its mask in the box. With *plane_axis* (0, 1 or 2) only the piece within that
    plane through the voxel (8-connected). Raises TooLarge past *max_voxels*: then the piece is not looked at whole
    (a click on healthy wood or on the air round the log would otherwise label the whole volume)."""
    from scipy import ndimage as ndi

    shape = np.asarray(labels_kji.shape)
    c = np.asarray([int(v) for v in kji])
    if np.any(c < 0) or np.any(c >= shape):
        raise ValueError(f"voxel {tuple(c)} is outside the volume {tuple(shape)}")
    value = int(labels_kji[tuple(c)])
    if plane_axis is not None:
        sl = [slice(None)] * 3
        sl[plane_axis] = slice(c[plane_axis], c[plane_axis] + 1)
        sub = _same(labels_kji[tuple(sl)], value)
        lab, _ = ndi.label(np.squeeze(sub, plane_axis), structure=np.ones((3, 3), bool))
        at = list(c)
        del at[plane_axis]
        mask = np.expand_dims(lab == lab[tuple(at)], plane_axis)
        n = int(mask.sum())
        if n > max_voxels:
            raise TooLarge(n)
        return tuple(sl), mask
    half = np.maximum(np.ceil(start_mm / np.asarray(spacing_kji, float)).astype(int), 2)
    lo, hi = np.maximum(c - half, 0), np.minimum(c + half + 1, shape)
    for it in range(32):
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        lab, _ = ndi.label(_same(labels_kji[box], value), structure=np.ones((3, 3, 3), bool))
        comp = lab == lab[tuple(c - lo)]
        del lab
        n = int(comp.sum())
        if n > max_voxels:
            raise TooLarge(n)
        idx = [np.flatnonzero(comp.any(axis=tuple(a for a in range(3) if a != ax))) for ax in range(3)]
        clo = np.array([i[0] for i in idx]) + lo
        chi = np.array([i[-1] for i in idx]) + lo + 1
        reach_lo, reach_hi = (clo == lo) & (lo > 0), (chi == hi) & (hi < shape)
        if not (reach_lo.any() or reach_hi.any()):
            box = tuple(slice(a, b) for a, b in zip(clo, chi))
            return box, comp[tuple(slice(a - l, b - l) for a, b, l in zip(clo, chi, lo))]
        step = half * 2 ** min(it, 6)                      # the box only grows, faster each round
        lo = np.where(reach_lo, np.maximum(lo - step, 0), lo)
        hi = np.where(reach_hi, np.minimum(hi + step, shape), hi)
    raise TooLarge(n)
