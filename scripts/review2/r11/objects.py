"""Every knot, rot and crack object of a log measured against the CT, and bright wood no label covers (round 11).

    python objects.py LABELS CASE OUT_DIR      (cwd: the data repo; LABELS a release .nii.gz or .seg.nrrd;
                                                on the laptop CT_DIR=<dir of <case>_0000.nii.gz>)

Physics behind the numbers: a knot is denser than the wood around it (brighter), rot and cracks are darker; a knot is
a cone from the pith outwards, so it is thicker across the log than a broad ray, which is a thin radial sheet tall
along the log. The reference is the local wood: the CT of healthy-wood voxels, median-filtered over about 20 mm
(other classes filled with the slice's wood median), so heartwood/sapwood and wet/dry zones cancel.

Writes OUT_DIR/<case>/objects.json:
- "ref": the log's wood median and the knot/rot residual medians;
- "knot", "rot", "crack": one record per 26-connected piece >= 20 mm3 (crack: >= 5 mm3): point (x, y, z), mm3, residual p25/median/p75
  (HU above the local wood), depth under the surface (min/median mm), radius from the slice centre (min/max mm),
  z extent (mm), tangential width (mm, at the piece's median radius), angle;
- "bright_wood": pieces of Healthy wood brighter than the local wood by max(80, half the log's knot residual) after an
  opening, >= 50 mm3 and deeper than 6 mm under the surface (the stripe/bark zone is a known convention), with the
  distance to the nearest Knot voxel; flagged only when knot-shaped: at most 80 mm along the log and >= 8 mm outwards;
and a crop per flagged item (cross-section and radial plane through it, CT | labels) under OUT_DIR/<case>/crops/.
Flags: knot with residual median < 30 HU (no denser than the wood: the models' box or a dark decayed knot), rot with
residual median > -20 HU (no darker than the wood), crack pieces at most 4 mm along the log (a gallery cut across), knot tall and thin (z extent >= 4 x tangential width and width
<= 3 mm: ray-like), and the 12 largest bright_wood pieces.
Memory: arrays are cropped to the log in-plane and kept as uint8/int16 (the laptop has ~5 GB free).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sheet import FONT, gray, load_case, overlay  # noqa: E402

S26 = np.ones((3, 3, 3), bool)


def local_wood(C, L, f=3, sigma_mm=8.0, zooms=(0.8, 0.8, 0.8)):
    """Mean CT of the healthy wood around each voxel on a grid downsampled by f: a Gaussian (sigma_mm) of CT x wood
    divided by the Gaussian of the wood mask (normalized convolution), so knots, rot and air do not pull it."""
    sl = (slice(None, None, f),) * 3
    w = (L[sl] == 1).astype(np.float32)
    c = C[sl].astype(np.float32) * w
    sig = [sigma_mm / (z * f) for z in zooms]
    num = ndi.gaussian_filter(c, sig)
    den = ndi.gaussian_filter(w, sig)
    return num / np.maximum(den, 1e-3)


def residual(C, L, zooms, f=3, chunk=48):
    """int16 (smoothed CT - local wood), computed in slabs along the log."""
    ref = local_wood(C, L, f, zooms=zooms)
    res = np.zeros(C.shape, np.int16)
    nz = C.shape[2]
    for a in range(0, nz, chunk):
        b = min(a + chunk, nz)
        a0, b0 = max(a - 3, 0), min(b + 3, nz)
        cs = ndi.gaussian_filter(C[:, :, a0:b0].astype(np.float32), 0.7)[:, :, a - a0:a - a0 + (b - a)]
        zi = np.arange(a, b) // f
        r = ref[:, :, np.minimum(zi, ref.shape[2] - 1)]
        r = np.repeat(np.repeat(r, f, 0), f, 1)[:C.shape[0], :C.shape[1]]
        res[:, :, a:b] = np.clip(cs - r, -32000, 32000).astype(np.int16)
    return res


def geometry(L, zooms):
    """Per slice: log centre; depth under the surface of every voxel in 0.5 mm steps (uint8, capped)."""
    log = (L != 0) & (L != 7)
    depth = np.zeros(L.shape, np.uint8)
    cen = np.full((L.shape[2], 2), np.nan, np.float32)
    for k in range(L.shape[2]):
        m = log[:, :, k]
        if not m.any():
            continue
        m = ndi.binary_fill_holes(m)
        depth[:, :, k] = np.minimum(ndi.distance_transform_edt(m, sampling=zooms[:2]) * 2, 255).astype(np.uint8)
        cen[k] = np.argwhere(m).mean(0)
    good = np.isfinite(cen[:, 0])
    for a in range(2):
        cen[:, a] = np.interp(np.arange(len(cen)), np.flatnonzero(good), cen[good, a])
    return depth, cen


def record(idx, res, dep, cen, zooms, off):
    x, y, z = idx
    dx, dy = (x - cen[z, 0]) * zooms[0], (y - cen[z, 1]) * zooms[1]
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    a0 = np.angle(np.exp(1j * ang).mean())
    da = np.angle(np.exp(1j * (ang - a0)))
    rm = float(np.median(r))
    q = np.percentile(res, [25, 50, 75])
    o = np.lexsort((x, y, z))[len(x) // 2]
    return {"point": [int(x[o]) + off[0], int(y[o]) + off[1], int(z[o])],
            "mm3": round(len(x) * float(np.prod(zooms)), 1),
            "res": [int(round(v)) for v in q], "depth_min": round(float(dep.min()) / 2, 1),
            "depth_med": round(float(np.median(dep)) / 2, 1), "r_min": round(float(r.min()), 1),
            "r_max": round(float(r.max()), 1), "z_mm": round(float((z.max() - z.min() + 1) * zooms[2]), 1),
            "tang_mm": round(float((np.percentile(da, 95) - np.percentile(da, 5)) * rm), 1),
            "angle_deg": round(float(np.rad2deg(a0)) % 360, 1)}


def objects(mask, res, depth, cen, zooms, min_mm3, off):
    try:
        lab, n = ndi.label(mask, S26, output=np.uint16)     # half of int32: the laptop has little memory
    except RuntimeError:
        lab, n = ndi.label(mask, S26)
    if not n:
        return []
    vox = float(np.prod(zooms))
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    out = []
    objs = ndi.find_objects(lab)
    for i in np.flatnonzero(sizes * vox >= min_mm3):
        if i == 0:
            continue
        sl = objs[i - 1]
        m = lab[sl] == i
        nzi = np.nonzero(m)
        idx = [nzi[a] + sl[a].start for a in range(3)]
        out.append(record(idx, res[sl][m].astype(np.float32), depth[sl][m], cen, zooms, off))
    del lab
    return out


def crop(C, L, it, cen, zooms, win, title, off, half_mm=35):
    """Cross-section (3x) and radial plane (1 px = 0.25 mm) through it['point'] (full-volume coordinates), CT | labels."""
    x, y, z = it["point"]
    h = int(half_mm / zooms[0])
    sl = (slice(max(x - h, 0), x + h), slice(max(y - h, 0), y + h), z)
    ct, lab = C[sl].astype(np.float32), L[sl]
    g = gray(ct, win)
    left = np.repeat(np.repeat(g, 3, 0), 3, 1)
    right = overlay(g, lab, 3)
    cx, cy = cen[z, 0] + off[0], cen[z, 1] + off[1]
    th = np.arctan2(y - cy, x - cx)
    r0 = np.hypot(x - cx, y - cy)
    s = np.arange(r0 + h, max(r0 - 2 * h, -h), -0.5)
    hz = int(45 / zooms[2])
    zz = np.arange(max(z - hz, 0), min(z + hz, C.shape[2] - 1), 0.5 * zooms[0] / zooms[2])
    S, Z = np.meshgrid(s, zz, indexing="ij")
    zi = np.clip(Z.astype(int), 0, C.shape[2] - 1)
    X = cen[zi, 0] + off[0] + S * np.cos(th)
    Y = cen[zi, 1] + off[1] + S * np.sin(th)
    pc = ndi.map_coordinates(C, [X, Y, Z], order=1, mode="nearest", output=np.float32)
    pl = ndi.map_coordinates(L, [X, Y, Z], order=0, mode="nearest")
    pg = gray(pc, win)
    ptop = np.repeat(np.repeat(pg, 2, 0), 2, 1)
    pbot = overlay(pg, pl, 2)
    H1, W1 = left.shape
    H2, W2 = ptop.shape
    im = Image.new("RGB", (max(2 * W1 + 30, 2 * W2 + 30), H1 + H2 + 70), "white")
    im.paste(Image.fromarray(left), (10, 25))
    im.paste(Image.fromarray(right), (W1 + 20, 25))
    im.paste(Image.fromarray(np.stack([ptop] * 3, -1)), (10, H1 + 60))
    im.paste(Image.fromarray(pbot), (W2 + 20, H1 + 60))
    d = ImageDraw.Draw(im)
    d.text((10, 4), title, fill=(0, 0, 0), font=FONT)
    d.text((10, H1 + 40), f"radial plane at {np.rad2deg(th) % 360:.0f} deg: up = outwards, "
           f"z {int(zz[0])}-{int(zz[-1])} left to right; the point at mid-length, s = its radius", fill=(0, 0, 0),
           font=FONT)
    for x0, y0, w, hh in ((10, 25, W1, H1), (W1 + 20, 25, W1, H1)):
        d.line([(x0 + w // 2 - 6, y0 + hh // 2), (x0 + w // 2 + 6, y0 + hh // 2)], fill=(0, 255, 255))
        d.line([(x0 + w // 2, y0 + hh // 2 - 6), (x0 + w // 2, y0 + hh // 2 + 6)], fill=(0, 255, 255))
    return im


def main(lab_path, case, out_dir):
    out = Path(out_dir) / case
    (out / "crops").mkdir(parents=True, exist_ok=True)
    L, C, zooms, win = load_case(lab_path, case)
    log2 = ((L != 0) & (L != 7)).any(axis=2)
    (x0, y0), (x1, y1) = np.argwhere(log2).min(0) - 4, np.argwhere(log2).max(0) + 5
    x0, y0 = max(x0, 0), max(y0, 0)
    off = (int(x0), int(y0))
    Lc = np.ascontiguousarray(L[x0:x1, y0:y1])
    res = residual(C[x0:x1, y0:y1], Lc, zooms)
    del C
    depth, cen = geometry(Lc, zooms)
    wood_med = None
    kres = float(np.median(res[Lc == 2][::10])) if (Lc == 2).any() else 0.0
    rres = float(np.median(res[Lc == 3][::5])) if (Lc == 3).any() else 0.0
    doc = {"case": case, "ref": {"knot_res": round(kres), "rot_res": round(rres)}, "offset": off}
    doc["knot"] = objects(Lc == 2, res, depth, cen, zooms, 20, off)
    doc["rot"] = objects(Lc == 3, res, depth, cen, zooms, 20, off)
    doc["crack"] = objects(Lc == 5, res, depth, cen, zooms, 5, off)
    tb = max(80.0, 0.5 * kres)
    bw = (Lc == 1) & (res > tb) & (depth > 12)
    bw = ndi.binary_opening(bw, np.ones((2, 2, 2), bool))
    cand = objects(bw, res, depth, cen, zooms, 50, off)
    del bw
    kn = np.argwhere(Lc == 2)
    tree = cKDTree(kn[::3] * np.asarray(zooms)) if len(kn) else None
    del kn
    for c in cand:
        p = (np.asarray(c["point"]) - [off[0], off[1], 0]) * np.asarray(zooms)
        c["to_knot_mm"] = round(float(tree.query(p)[0]), 1) if tree is not None else None
    cand.sort(key=lambda c: -c["mm3"])
    doc["bright_wood"] = cand
    doc["bright_thr"] = round(tb)
    flags = []
    for c in doc["knot"]:
        if c["res"][1] < 30:
            flags.append(("knot_dim", c))
        elif c["z_mm"] >= 4 * max(c["tang_mm"], 0.1) and c["tang_mm"] <= 3:
            flags.append(("knot_raylike", c))
    for c in doc["rot"]:
        if c["res"][1] > -20:
            flags.append(("rot_notdark", c))
    # a crack runs along the log; a piece a few slices thick is a gallery cut across (insect by the conventions)
    short = sorted([c for c in doc["crack"] if c["z_mm"] <= 4.0], key=lambda c: -c["mm3"])
    doc["crack_short"] = {"n": len(short), "mm3": round(sum(c["mm3"] for c in short), 1)}
    for c in short[:8]:
        flags.append(("crack_short", c))
    # a knot is short along the log and runs outwards; bright growth-ring bands and heartwood zones are long along it
    for c in [c for c in cand if c["z_mm"] <= 80 and c["r_max"] - c["r_min"] >= 8][:12]:
        flags.append(("bright_wood", c))
    del res, depth, Lc
    _, C, _, _ = load_case(lab_path, case)
    cenf = cen
    doc["flags"] = []
    for k, (kind, c) in enumerate(flags[:60]):
        name = f"{kind}_{k:02d}_{c['point'][0]}_{c['point'][1]}_{c['point'][2]}.png"
        t = (f"{case} {kind} at {c['point']} {c['mm3']} mm3, res {c['res']} HU, depth {c['depth_min']}-"
             f"{c['depth_med']} mm, z {c['z_mm']} mm, tang {c['tang_mm']} mm")
        crop(C, L, c, cenf, zooms, win, t, off).save(out / "crops" / name, optimize=True)
        doc["flags"].append({"kind": kind, "file": name, **c})
    (out / "objects.json").write_text(json.dumps(doc, indent=1))
    print("done", case, len(doc["knot"]), len(doc["rot"]), len(doc["crack"]), len(cand), len(flags), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
