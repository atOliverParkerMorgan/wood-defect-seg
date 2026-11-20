"""Dataset v1.0, item 1: the blind point audit (docs/NEXT_PHASE.md, 0.2). Sampling and image rendering.

A stratified random sample of voxels, shown to the author as CT only (no labels), who names each voxel's class on a
page (scripts/release_v1/audit_page.html). Comparing the answers with the labels afterwards (audit_analyze.py) gives
the labels' accuracy per class, measured outside the labelling pipeline.

Strata: on the 31 logs, PER_CLASS voxels of each class 1-6, drawn uniformly from all voxels of that class over all logs
(a log's share of the class decides how many of its voxels are drawn); on the gold parts, GOLD_PER_CLASS of each
class of gold v9, as controls (the author's agreement with the CVAT annotators). REPEAT of all points are flagged for
a second round two weeks later (intra-rater agreement). The order is shuffled and the ids carry no information.

    python audit_sample.py OUT_DIR [--logs-dir data/release/final_labels_2026-11-20/logs]
                                   [--gold-dir data/raw/labels_final_v9] [--hand-dir data/raw/labels]
OUT_DIR/
  key.json          the private key: every point's case, voxel, stratum, labels (release, gold v9, hand), the
                    stratum sizes. Never published with the page.
  points.json       what the page gets: id, case, sprite and row, where the point sits in each panel, repeat flag
  img/s<NN>.jpg     sprites: SPRITE_ROWS points each, a row = 3 panels of PANEL px (whole cross-section, a ZOOM_VOX
                    voxel crop around the point, the plane along the log through the point and the log's centre)
(cwd: the data repo; the logs' CT paths come from data/annotation/cases/<log>/meta.json, the gold CT from
data/raw/images/<part>_0000.nii.gz)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

CLASSES = {1: "Healthy wood", 2: "Knot", 3: "Rot", 4: "Bark", 5: "Crack", 6: "Insect galleries"}
PER_CLASS = 100
GOLD_PER_CLASS = 20
REPEAT = 100
SEED = 20261121
PANEL = 288
ZOOM_VOX = 64
SPRITE_ROWS = 12
EDGE_SLICES = 2                 # no point within this many slices of a volume's first/last slice or of label 7


def _counts(L: np.ndarray) -> np.ndarray:
    return np.bincount(L.ravel(), minlength=8)[:8]


def _valid_z(L: np.ndarray, axis: int) -> np.ndarray:
    other = tuple(k for k in range(3) if k != axis)
    ok = ~(L == 7).any(axis=other)
    ok[:EDGE_SLICES] = False
    ok[-EDGE_SLICES:] = False
    # away from label-7 slices too
    bad = np.flatnonzero(~ok)
    for b in bad:
        ok[max(b - EDGE_SLICES, 0): b + EDGE_SLICES + 1] = False
    return ok


def _draw(L: np.ndarray, c: int, k: int, rng: np.random.Generator, axis: int, zok: np.ndarray) -> list:
    """k distinct voxels of class c, uniform over the class (rejection sampling on random flat indices)."""
    out: set = set()
    tries = 0
    while len(out) < k and tries < 2000:
        idx = rng.integers(0, L.size, size=1_000_000)
        hit = idx[L.ravel(order="K")[idx] == c] if L.flags.c_contiguous else idx[L.reshape(-1, order="F")[idx] == c]
        for i in hit:
            p = np.unravel_index(int(i), L.shape, order="C" if L.flags.c_contiguous else "F")
            if zok[p[axis]]:
                out.add(tuple(int(v) for v in p))
                if len(out) >= k:
                    break
        tries += 1
    return sorted(out)


def _window(ct: np.ndarray, mat: np.ndarray) -> tuple:
    v = ct[mat][:: max(1, int(mat.sum() // 2_000_000))]
    lo, hi = np.percentile(v, [0.5, 99.9]) if v.size else (float(ct.min()), float(ct.max()))
    return float(min(lo, -900.0)), float(hi)


def _gray(a: np.ndarray, win: tuple) -> np.ndarray:
    lo, hi = win
    return (np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1e-3), 0, 1) * 255).astype(np.uint8)


def _resize(img: np.ndarray, size: int, order: int) -> np.ndarray:
    from scipy import ndimage as ndi

    z = (size / img.shape[0], size / img.shape[1])
    return ndi.zoom(img, z, order=order, mode="nearest")[:size, :size]


def render(ct: np.ndarray, zooms, axis: int, p: tuple, centre: tuple, win: tuple) -> tuple:
    """The 3 panels for point p (voxel indices), and where p sits in each (fractions of the panel)."""
    from scipy import ndimage as ndi

    a, b = [k for k in range(3) if k != axis]
    sl = [slice(None)] * 3
    sl[axis] = p[axis]
    S = np.asarray(ct[tuple(sl)], np.float32)                       # in-plane slice, rows = axis a, cols = axis b
    # 1. whole cross-section, square-padded
    n = max(S.shape)
    pad = np.full((n, n), win[0], np.float32)
    pad[: S.shape[0], : S.shape[1]] = S
    ctx = _resize(_gray(pad, win), PANEL, 1)
    ctx_at = [p[a] / n, p[b] / n]
    # 2. zoom: ZOOM_VOX voxels around p, nearest-neighbour (a voxel stays a block)
    h = ZOOM_VOX // 2
    Z = np.full((ZOOM_VOX, ZOOM_VOX), win[0], np.float32)
    ra0, rb0 = p[a] - h, p[b] - h
    ia = slice(max(ra0, 0), min(ra0 + ZOOM_VOX, S.shape[0]))
    ib = slice(max(rb0, 0), min(rb0 + ZOOM_VOX, S.shape[1]))
    Z[ia.start - ra0: ia.stop - ra0, ib.start - rb0: ib.stop - rb0] = S[ia, ib]
    zoom = _resize(_gray(Z, win), PANEL, 0)
    zoom_frac = ZOOM_VOX / n
    # 3. along the log: the plane through p containing the log axis and the direction from the log's centre to p
    da, db = (p[a] - centre[0]) * zooms[a], (p[b] - centre[1]) * zooms[b]
    r = float(np.hypot(da, db))
    ua, ub = (da / r, db / r) if r > 1.0 else (1.0, 0.0)
    step = min(zooms[a], zooms[b])                                  # mm per output pixel, both directions
    half_mm = h * step
    s = np.linspace(half_mm, -half_mm, ZOOM_VOX * 2)                # outward first (top of the image)
    t = np.linspace(-half_mm, half_mm, ZOOM_VOX * 2)
    S2, T2 = np.meshgrid(s, t, indexing="ij")
    coords = np.zeros((3,) + S2.shape, np.float32)
    coords[a] = p[a] + S2 * ua / zooms[a]
    coords[b] = p[b] + S2 * ub / zooms[b]
    coords[axis] = p[axis] + T2 / zooms[axis]
    lo = [max(int(np.floor(coords[k].min())) - 1, 0) for k in range(3)]
    hi = [min(int(np.ceil(coords[k].max())) + 2, ct.shape[k]) for k in range(3)]
    sub = np.asarray(ct[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], np.float32)
    for k in range(3):
        coords[k] -= lo[k]
    A = ndi.map_coordinates(sub, coords, order=1, mode="constant", cval=win[0])
    along = _resize(_gray(A, win), PANEL, 1)
    return np.concatenate([ctx, zoom, along], axis=1), {"ctx": ctx_at, "zoom_frac": zoom_frac,
                                                        "along_mm": round(2 * half_mm, 1), "zoom_mm": round(ZOOM_VOX * step, 1)}


def main():
    from PIL import Image

    from wood_seg.annotation import volumes

    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--logs-dir", type=Path, default=Path("data/release/final_labels_2026-11-20/logs"))
    ap.add_argument("--gold-dir", type=Path, default=Path("data/raw/labels_final_v9"))
    ap.add_argument("--hand-dir", type=Path, default=Path("data/raw/labels"))
    ap.add_argument("--only", default="", help="comma list of cases (a test run)")
    ap.add_argument("--ct-dir", type=Path, default=None, help="logs' CT as <log>_0000.nii.gz here (else meta.json)")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    only = set(filter(None, args.only.split(",")))
    logs = sorted(p.name[:-7] for p in args.logs_dir.glob("*.nii.gz") if not only or p.name[:-7] in only)
    golds = sorted(p.name[:-7] for p in args.gold_dir.glob("*.nii.gz") if not only or p.name[:-7] in only)

    # pass 1: class counts per case (the stratum sizes and the allocation)
    counts = {}
    for c in logs:
        counts[c] = _counts(volumes.load(args.logs_dir / f"{c}.nii.gz", np.uint8).data).tolist()
    for g in golds:
        counts[g] = _counts(volumes.load(args.gold_dir / f"{g}.nii.gz", np.uint8).data).tolist()
    alloc = {}
    strata = {}
    for kind, cases, k in (("log", logs, PER_CLASS), ("gold", golds, GOLD_PER_CLASS)):
        for cls in CLASSES:
            N = np.array([counts[c][cls] for c in cases], float)
            strata[f"{kind}:{cls}"] = {"N_vox": int(N.sum()), "n": k}
            if N.sum() == 0:
                continue
            for c, m in zip(cases, rng.multinomial(k, N / N.sum())):
                if m:
                    alloc.setdefault(c, {})[cls] = int(m)

    # pass 2: per case, draw the voxels and render them
    pts = []
    for c in logs + golds:
        if c not in alloc:
            continue
        kind = "log" if c in logs else "gold"
        lab_path = (args.logs_dir if kind == "log" else args.gold_dir) / f"{c}.nii.gz"
        vol = volumes.load(lab_path, np.uint8)
        L, zooms = vol.data, tuple(float(z) for z in vol.zooms)
        axis = volumes.infer_log_axis(L.shape, zooms)
        if kind == "log" and args.ct_dir is not None:
            ct_path = args.ct_dir / f"{c}_0000.nii.gz"
        elif kind == "log":
            meta = json.loads((Path("data/annotation/cases") / c / "meta.json").read_text())
            ct_path = Path(meta["ct"])
        else:
            ct_path = Path("data/raw/images") / f"{c}_0000.nii.gz"
        ct = volumes.load(ct_path).data
        assert ct.shape == L.shape, (c, ct.shape, L.shape)
        mat = (L >= 1) & (L <= 6)
        win = _window(ct, mat)
        hand = None
        if kind == "gold" and (args.hand_dir / f"{c}.nii.gz").exists():
            hand = volumes.load(args.hand_dir / f"{c}.nii.gz", np.uint8).data
        zok = _valid_z(L, axis)
        other = [k for k in range(3) if k != axis]
        for cls, k in sorted(alloc[c].items()):
            for p in _draw(L, cls, k, rng, axis, zok):
                sl = [slice(None)] * 3
                sl[axis] = p[axis]
                m = mat[tuple(sl)]
                ys, xs = np.nonzero(m)
                centre = (float(ys.mean()), float(xs.mean())) if len(ys) else (p[other[0]], p[other[1]])
                strip, where = render(ct, zooms, axis, p, centre, win)
                pts.append({"case": c, "kind": kind, "voxel": list(p), "stratum": f"{kind}:{cls}", "label": cls,
                            "hand": int(hand[p]) if hand is not None else None, "strip": strip, **where})
        print(f"{c}: {sum(alloc[c].values())} points, window {win[0]:.0f}..{win[1]:.0f}", flush=True)
        del ct, L, mat, hand

    # shuffle, number, repeat flags, sprites
    order = list(range(len(pts)))
    random.Random(SEED).shuffle(order)
    rep = set(random.Random(SEED + 1).sample(range(len(pts)), min(REPEAT, len(pts))))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "img").mkdir(exist_ok=True)
    key, page = {}, []
    for n, i in enumerate(order):
        q = pts[i]
        pid = f"p{n + 1:03d}"
        sprite, row = divmod(n, SPRITE_ROWS)
        q["id"], q["sprite"], q["row"] = pid, f"img/s{sprite:02d}.jpg", row
        key[pid] = {k: v for k, v in q.items() if k != "strip"} | {"repeat": i in rep}
        page.append({"id": pid, "case": q["case"], "sprite": q["sprite"], "row": row, "ctx": [round(v, 4) for v in q["ctx"]],
                     "zoom_frac": round(q["zoom_frac"], 4), "zoom_mm": q["zoom_mm"], "along_mm": q["along_mm"],
                     "repeat": i in rep})
    for s in range(0, len(order), SPRITE_ROWS):
        rows = [pts[i]["strip"] for i in order[s: s + SPRITE_ROWS]]
        Image.fromarray(np.concatenate(rows, axis=0)).save(args.out / "img" / f"s{s // SPRITE_ROWS:02d}.jpg",
                                                           quality=86, optimize=True)
    (args.out / "key.json").write_text(json.dumps({"seed": SEED, "strata": strata, "counts": counts,
                                                   "classes": CLASSES, "points": key}, indent=1))
    (args.out / "points.json").write_text(json.dumps({"panel": PANEL, "sprite_rows": SPRITE_ROWS, "points": page}))
    print(f"{len(page)} points, {len(rep)} for the repeat round -> {args.out}")


if __name__ == "__main__":
    main()
