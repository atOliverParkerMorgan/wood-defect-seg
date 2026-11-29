"""The render service for reviewing by eye (docs/REVIEW_KIT.md). Runs as one long job on a node; requests are JSON
files dropped into RQ/in, answers are PNGs in RQ/out/<request id>/ (plus done.json). Volumes stay cached (the last
CACHE cases), so a request on a loaded log answers in seconds.

    python serve.py RQ_DIR [HOURS]

Request: {"id": "...", "items": [item, ...]}; item keys:
  case        DUB_14 or a gold part (dub_5_part2)
  view        section | radial | long | polar | knot
  z           slice (section, polar); z0, z1 (radial, long; default the whole log)
  center      [row, col] voxels (section; default the pith at z)
  half_mm     section half width (default 40)
  az_deg      radial / long azimuth (knots._frame convention)
  r_max_mm    radial / long reach (default 160)
  up_mm, depth_mm, a0_deg, a1_deg, slab   polar
  knot        (view knot) an id of the knot instance volume: cross-section at its largest section + radial plane
  inst        a directory of instance volumes (<case>.nii.gz) to outline (red = `highlight`, yellow = others)
  layer       a directory of uint8 layers (<case>.nii.gz) to outline, one colour per value
  classes     label classes to outline (default [2, 3, 4, 5, 6])
  release     label release (default the registry's current one); labels_dir overrides it with a folder
  title       text over the image (default a description of the item)
  px_per_mm   image scale (default 4; polar strips of a full turn need max_side or a shorter arc to stay readable)
Paths are relative to the data repo (~/wood-defect-seg). The pith line comes from PITH_DIR (pith_check.pith_choice).
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "value"))
from pith_check import pith_choice  # noqa: E402

from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402
from wood_seg.review import render as R  # noqa: E402
from wood_seg.versions import release_dir  # noqa: E402

CACHE = int(os.environ.get("RQ_CACHE", 3))
PITH_DIR = Path(os.environ.get("PITH_DIR", str(Path.home() / "val" / "pith2")))
REPO = Path(os.environ.get("DATA_REPO", str(Path.home() / "wood-defect-seg")))
GOLD = os.environ.get("GOLD", "data/raw/labels_final_v10")
_cache: "OrderedDict[tuple, dict]" = OrderedDict()


def _paths(case: str, release=None, labels_dir=None):
    if labels_dir:
        lp = REPO / labels_dir / f"{case}.nii.gz"
    elif "_part" in case:
        lp = REPO / GOLD / f"{case}.nii.gz"
    else:
        lp = REPO / release_dir(release, path=HERE.parents[2] / "configs" / "versions.json") / "logs" / f"{case}.nii.gz"
    if "_part" in case:
        cp = REPO / "data/raw/images" / f"{case}_0000.nii.gz"
    else:
        cp = REPO / json.loads((REPO / "data/annotation/cases" / case / "meta.json").read_text())["ct"]
    return lp, cp


def load(case: str, release=None, labels_dir=None) -> dict:
    key = (case, release, labels_dir)
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    lp, cp = _paths(case, release, labels_dir)
    lab = volumes.load(lp, np.uint8)
    ct = volumes.load(cp).data
    axis = volumes.infer_log_axis(lab.data.shape, lab.zooms)
    ch = pith_choice(case, PITH_DIR)
    pith = np.load(ch["npz"])["line"].astype(float) if ch["npz"].exists() else None
    d = {"labels": lab.data, "ct": ct, "zooms": lab.zooms, "axis": axis, "pith": pith, "extra": {}, "lp": str(lp)}
    _cache[key] = d
    while len(_cache) > CACHE:
        _cache.popitem(last=False)
    return d


def _extra(d: dict, case: str, folder: str):
    if folder not in d["extra"]:
        p = REPO / folder / f"{case}.nii.gz"
        d["extra"][folder] = volumes.load(p).data if p.exists() else None
    return d["extra"][folder]


def render_item(it: dict):
    case = it["case"]
    d = load(case, it.get("release"), it.get("labels_dir"))
    ct, L, axis, zooms, pith = d["ct"], d["labels"], d["axis"], d["zooms"], d["pith"]
    n = L.shape[axis]
    vols = {"labels": L}
    if it.get("inst"):
        v = _extra(d, case, it["inst"])
        if v is not None:
            vols["inst"] = v
    if it.get("layer"):
        v = _extra(d, case, it["layer"])
        if v is not None:
            vols["layer"] = v
    classes = it.get("classes", [2, 3, 4, 5, 6])
    view = it["view"]
    hl = it.get("highlight")
    if view == "knot":
        return _knot(it, d, vols, classes)
    if view == "section":
        z = int(it["z"])
        c = it.get("center") or (list(pith[z]) if pith is not None else [s / 2 for k, s in enumerate(L.shape)
                                                                          if k != axis])
        g, crops, mm = R.section(ct, vols, axis, zooms, z, c, float(it.get("half_mm", 40)), int(it.get("slab", 1)))
        title = it.get("title", f"{case} section z={z} at {[round(v) for v in c]}")
        return R.compose(g, mm, R.overlays_for(crops, classes, hl), title, px_per_mm=it.get("px_per_mm"))
    if view in ("radial", "long"):
        z0, z1 = int(it.get("z0", 0)), int(it.get("z1", n))
        az = float(it.get("az_deg", 0))
        rmax = float(it.get("r_max_mm", 160))
        f = R.radial if view == "radial" else R.long
        g, crops, mm = f(ct, vols, pith, axis, zooms, az, z0, z1, rmax)
        title = it.get("title", f"{case} {view} az={az:.0f} z={z0}..{z1} (r up, z across)")
        return R.compose(g, mm, R.overlays_for(crops, classes, hl), title, px_per_mm=it.get("px_per_mm"),
                         max_side=int(it.get("max_side", R.MAX_SIDE)))
    if view == "polar":
        z = int(it["z"])
        g, crops, mm, info = R.polar(ct, L, {k: v for k, v in vols.items() if k != "labels"}, axis, zooms, z,
                                     float(it.get("up_mm", 12)), float(it.get("depth_mm", 30)), int(it.get("slab", 3)),
                                     float(it.get("a0_deg", 0)), float(it.get("a1_deg", 360)))
        title = it.get("title", f"{case} polar z={z} a={it.get('a0_deg', 0)}..{it.get('a1_deg', 360)} "
                                f"(rows: {it.get('up_mm', 12)} mm above the inner bark edge .. {it.get('depth_mm', 30)} "
                                f"mm below)")
        return R.compose(g, mm, R.overlays_for(crops, classes, hl), title, px_per_mm=it.get("px_per_mm"),
                         max_side=int(it.get("max_side", 1400)))
    raise ValueError(f"unknown view {view}")


def _knot(it, d, vols, classes):
    """A knot of the instance volume: its largest cross-section (half_mm round it) beside the radial plane at its
    azimuth over its stretch of the log +- 30 mm."""
    from PIL import Image
    from scipy import ndimage as ndi

    inst = vols["inst"]
    k = int(it["knot"])
    axis, zooms, pith = d["axis"], d["zooms"], d["pith"]
    sl = ndi.find_objects((np.asarray(inst) == k).astype(np.uint8))[0]
    sub = np.asarray(inst[sl]) == k
    per_z = sub.sum(axis=tuple(a for a in range(3) if a != axis))
    z = sl[axis].start + int(np.argmax(per_z))
    I = np.asarray(slice_of(inst, axis, z))
    ys, xs = np.nonzero(I == k)
    g, crops, mm = R.section(d["ct"], vols, axis, zooms, z, (ys.mean(), xs.mean()), float(it.get("half_mm", 40)))
    a = R.compose(g, mm, R.overlays_for(crops, [], k), f"{it['case']} knot {k} z={z}")
    idx = np.argwhere(sub) + np.array([s.start for s in sl])
    from wood_seg.analysis.knots import _frame

    r, azr, _ = _frame(inst.shape, axis, pith, zooms, idx)
    az = float(np.degrees(np.arctan2(np.sin(azr).mean(), np.cos(azr).mean())))
    za = float(zooms[axis])
    z0, z1 = sl[axis].start - int(30 / za), sl[axis].stop + int(30 / za)
    rmax = float(np.nanmax(r)) + 25
    g2, crops2, mm2 = R.radial(d["ct"], vols, pith, axis, zooms, az, z0, z1, rmax)
    b = R.compose(g2, mm2, R.overlays_for(crops2, classes if it.get("labels_too") else [], k),
                  f"radial az={az:.0f} z={z0}..{z1}")
    W = a.width + b.width
    im = Image.new("RGB", (W, max(a.height, b.height)), "white")
    im.paste(a, (0, 0))
    im.paste(b, (a.width, 0))
    return im


def serve(rq: Path, hours: float):
    inbox, out, done = rq / "in", rq / "out", rq / "done"
    for p in (inbox, out, done):
        p.mkdir(parents=True, exist_ok=True)
    t_end = time.time() + hours * 3600
    while time.time() < t_end:
        (rq / "alive").write_text(f"{time.time():.0f} {os.uname().nodename} cached={[k[0] for k in _cache]}\n")
        reqs = sorted(inbox.glob("*.json"), key=lambda p: p.stat().st_mtime)
        if not reqs:
            time.sleep(1.0)
            continue
        p = reqs[0]
        try:
            req = json.loads(p.read_text())
        except Exception:
            time.sleep(0.5)
            continue
        rid = req.get("id", p.stem)
        od = out / rid
        od.mkdir(parents=True, exist_ok=True)
        log = []
        items = sorted(enumerate(req["items"]), key=lambda t: t[1]["case"])   # one case at a time
        t0 = time.time()
        for i, it in items:
            name = it.get("name", f"{i:03d}")
            try:
                im = render_item(it)
                im.save(od / f"{name}.png")
                log.append({"i": i, "name": name, "ok": True})
            except Exception as e:  # noqa: BLE001 - one bad item must not stop the service
                log.append({"i": i, "name": name, "ok": False, "error": f"{type(e).__name__}: {e}",
                            "trace": traceback.format_exc()[-800:]})
        (od / "done.json").write_text(json.dumps({"id": rid, "seconds": round(time.time() - t0, 1), "items": log},
                                                 indent=1))
        p.rename(done / p.name)


if __name__ == "__main__":
    serve(Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 48.0)
