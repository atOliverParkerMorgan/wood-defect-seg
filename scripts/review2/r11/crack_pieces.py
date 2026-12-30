"""Every crack piece of a log by its shape along the log (round 11, 2026-12-13): labels only, cheap.

    python crack_pieces.py LABELS CASE OUT_DIR      (LABELS a release .nii.gz or .seg.nrrd)

A check or shake runs along the grain: its sheet contains the log's axis, so it is long along the log and its normal
lies across it. A piece of open gap confined to a few slices (short along the log) whose flat side faces along the log
(normal within 30 degrees of the axis) is a gallery cut in one cross-section, which the conventions call Insect; the
crack redraw's transverse rule only took such networks when at least 15 mm across, the speck rule only pieces that are
not sheets. A piece also counts as "continued" when other crack lies within 1.5 mm in-plane of it on the slices 3-12 mm
beyond its ends (a crack the redraw cut, `crack.rules.continues_along`'s idea), and as touching Insect when it does.

Writes OUT_DIR/<case>.json: per piece (>= 1 mm3) z extent mm, in-plane extent mm, mm3, |cos| of the thinnest PCA axis
with the log axis, depth under the surface (mm, median), continued, touches_insect, point; and totals by kind:
"short_flat" (z <= 4 mm, |cos| >= 0.87), "short" (z <= 4 mm), with and without continuation.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

S26 = np.ones((3, 3, 3), bool)


def label16(mask):
    """26-connected components in uint16 when they fit (half the memory of int32: the laptop has little)."""
    try:
        return ndi.label(mask, S26, output=np.uint16)
    except RuntimeError:
        return ndi.label(mask, S26)


def load(path):
    if str(path).endswith(".nrrd"):
        import nrrd
        L, h = nrrd.read(str(path))
        return np.asarray(L, np.uint8), [float(abs(h["space directions"][a][a])) for a in range(3)]
    import nibabel as nib
    n = nib.load(str(path))
    return np.asarray(n.dataobj, np.uint8), [float(z) for z in n.header.get_zooms()[:3]]


def main(lab_path, case, out_dir):
    L, zooms = load(lab_path)
    log2 = ((L != 0) & (L != 7)).any(axis=2)
    (x0, y0), (x1, y1) = np.argwhere(log2).min(0), np.argwhere(log2).max(0) + 1
    v = L[x0:x1, y0:y1]
    crack = v == 5
    ins = v == 6
    shape = v.shape
    del L, v
    lab, n = label16(crack)
    del crack
    objs = ndi.find_objects(lab)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    vox = float(np.prod(zooms))
    # depth under the surface per slice is costly on the whole log: take it only where pieces are
    rows = []
    zs = np.asarray(zooms)
    for i in range(1, n + 1):
        if sizes[i] * vox < 1.0:
            continue
        o = objs[i - 1]
        m = lab[o] == i
        p = np.argwhere(m) + [s.start for s in o]
        zext = (o[2].stop - o[2].start) * zooms[2]
        inpl = max((o[0].stop - o[0].start) * zooms[0], (o[1].stop - o[1].start) * zooms[1])
        q = p * zs
        if len(q) >= 4:
            w, v = np.linalg.eigh(np.cov((q - q.mean(0)).T))
            cosz = float(abs(v[2, 0]))
            sd = np.sqrt(np.maximum(w, 0))
            flat = bool(sd[0] * 3 <= sd[1])
        else:
            cosz, flat = 1.0, True
        # continued: other crack within 1.5 mm in-plane on slices 3-12 mm beyond either end
        r = int(np.ceil(1.5 / zooms[0]))
        foot = ndi.binary_dilation(m.any(axis=2), iterations=r)
        cont = False
        for a, b in ((o[2].start - int(12 / zooms[2]), o[2].start - int(3 / zooms[2])),
                     (o[2].stop + int(3 / zooms[2]), o[2].stop + int(12 / zooms[2]))):
            a, b = max(a, 0), min(b, shape[2])
            if b <= a:
                continue
            xs = slice(max(o[0].start - r, 0), o[0].stop + r)
            ys = slice(max(o[1].start - r, 0), o[1].stop + r)
            f = np.zeros((xs.stop - xs.start, ys.stop - ys.start), bool)
            f[o[0].start - xs.start:o[0].start - xs.start + foot.shape[0],
              o[1].start - ys.start:o[1].start - ys.start + foot.shape[1]] = foot
            f = ndi.binary_dilation(f, iterations=r)
            blk = lab[xs, ys, a:b]
            if ((blk > 0) & (blk != i) & f[:, :, None]).any():
                cont = True
                break
        g = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in o)
        touch = bool((ndi.binary_dilation(lab[g] == i, S26) & ins[g]).any())
        mid = p[len(p) // 2]
        rows.append({"point": [int(mid[0]) + int(x0), int(mid[1]) + int(y0), int(mid[2])],
                     "mm3": round(float(sizes[i] * vox), 1), "z_mm": round(zext, 1), "inplane_mm": round(inpl, 1),
                     "cosz": round(cosz, 2), "flat": flat, "continued": cont, "touches_insect": touch})
    tot = {}
    for k, f in (("all", lambda r: True), ("short", lambda r: r["z_mm"] <= 4.0),
                 ("short_flat", lambda r: r["z_mm"] <= 4.0 and r["cosz"] >= 0.87),
                 ("short_flat_alone", lambda r: r["z_mm"] <= 4.0 and r["cosz"] >= 0.87 and not r["continued"]),
                 ("short_alone", lambda r: r["z_mm"] <= 4.0 and not r["continued"])):
        sel = [r for r in rows if f(r)]
        tot[k] = {"n": len(sel), "cm3": round(sum(r["mm3"] for r in sel) / 1e3, 3)}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{case}.json").write_text(json.dumps({"case": case, "zooms": zooms, "totals": tot, "pieces": rows}))
    print(case, json.dumps(tot), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
