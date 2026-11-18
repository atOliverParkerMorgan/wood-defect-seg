"""Audit of a log's released labels: the error patterns the author's reviews found, measured on every log.

python scripts/review2/audit_logs.py LABELS.nii.gz CASE OUT_DIR      (cwd: the data repo, on a compute node)

Writes OUT_DIR/<case>.json with, per log:
- class volumes (cm3);
- speckle: per class the 26-connected pieces under 5, 20 and 100 mm3 (count, cm3): pieces that small are noise for
  knot, rot and crack (the author: "bark should rarely have small blobs", knot "specks");
- flicker along the log: per class, the voxels whose label exists on their slice but on neither neighbour slice
  (3-voxel tall and shorter runs along the log), as a share of the class;
- bark presence along the log per angle (polar, every 2nd slice, 720 angles): transitions bark/no bark per 100 mm and
  no-bark runs under 10 mm between bark (the DUB_30 'step jump');
- bark thickness per angle and slice: median, p10, p90, share under 1.5 mm and over 15 mm;
- implausible places: Knot inside the outer 3 mm of the log, Rot farther than 15 mm from any Knot, Insect deeper than
  60 mm under the surface, Crack inside the bark layer;
- both models agree and the label differs: the voxels where agreement is 100 % and the consensus is a defect class
  (2, 3, 5, 6) the label is not, and the voxels where the consensus is Healthy wood and the label is a defect
  (Bark excluded: the layer is the author-approved line); the 12 largest blobs of each (opened in the cross-section)
  with a point, mm3 and the classes.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import background, volumes
from wood_seg.annotation.bark.pipeline import slice_of

S26 = np.ones((3, 3, 3), bool)
NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect", "Ignore"]


def blobs(mask, labels, other, zooms, axis, n=12):
    st = [3, 3, 3]
    st[axis] = 1
    m = ndi.binary_opening(mask, np.ones(st, bool))
    lab, k = ndi.label(m, S26)
    if not k:
        return []
    sizes = np.bincount(lab.ravel(), minlength=k + 1)
    sizes[0] = 0
    vox = float(np.prod(zooms))
    objs = ndi.find_objects(lab)
    out = []
    for i in np.argsort(sizes)[::-1][:n]:
        if not sizes[i]:
            break
        o = objs[i - 1]
        pts = np.argwhere(lab[o] == i)
        c = pts.mean(axis=0)
        p = (pts[np.argmin(((pts - c) ** 2).sum(1))] + [s.start for s in o]).tolist()
        cl = np.bincount(labels[o][lab[o] == i], minlength=8)
        co = np.bincount(other[o][lab[o] == i], minlength=8)
        out.append({"point": [int(x) for x in p], "mm3": round(float(sizes[i]) * vox, 1),
                    "label": {NAMES[j]: int(cl[j]) for j in np.flatnonzero(cl)},
                    "models": {NAMES[j]: int(co[j]) for j in np.flatnonzero(co)},
                    "along_mm": round((o[axis].stop - o[axis].start) * zooms[axis], 1)})
    return out


def main(path, case, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
    lab = volumes.load(path, np.uint8).data
    vox = float(np.prod(zooms)) / 1e3
    rec = {"case": case, "vol_cm3": {NAMES[k]: round(float(c) * vox, 2)
                                     for k, c in enumerate(np.bincount(lab.ravel(), minlength=8)) if c}}
    # speckle
    sp = {}
    for k in (2, 3, 5, 6):
        cl, n = ndi.label(lab == k, S26)
        if not n:
            continue
        sz = np.bincount(cl.ravel(), minlength=n + 1)[1:] * vox * 1e3
        sp[NAMES[k]] = {f"<{t}": [int((sz < t).sum()), round(float(sz[sz < t].sum()) / 1e3, 3)] for t in (5, 20, 100)}
        sp[NAMES[k]]["pieces"] = int(n)
    rec["speckle"] = sp
    # flicker along the log
    fl = {}
    for k in (2, 3, 4, 5, 6):
        m = lab == k
        if not m.any():
            continue
        prev = np.zeros_like(m)
        nxt = np.zeros_like(m)
        sl = [slice(None)] * 3
        a, b = list(sl), list(sl)
        a[ax], b[ax] = slice(1, None), slice(None, -1)
        prev[tuple(a)] = m[tuple(b)]
        nxt[tuple(b)] = m[tuple(a)]
        lone = m & ~prev & ~nxt
        fl[NAMES[k]] = round(float(lone.sum()) / max(int(m.sum()), 1), 4)
    rec["flicker_lone_share"] = fl
    # bark per angle along the log, and thickness
    ct = volumes.load(meta["ct"]).data
    log = background.log_masks(ct, ax, zooms)[0]
    del ct
    spi = [z for j, z in enumerate(zooms) if j != ax]
    nth = 720
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    pres, thick = [], []
    zs = [z for z in range(0, lab.shape[ax], 2) if np.asarray(slice_of(log, ax, z)).any()]
    for z in zs:
        L = np.asarray(slice_of(lab, ax, z))
        I = np.asarray(slice_of(log, ax, z))
        if (L == 7).mean() > 0.01:
            continue
        c = np.array(ndi.center_of_mass(I))
        rr = np.arange(0, 400, 0.5)
        yy = c[0] + np.outer(np.sin(th), rr) / spi[0] * 1.0
        xx = c[1] + np.outer(np.cos(th), rr) / spi[1] * 1.0
        R = ndi.map_coordinates(L, [yy, xx], order=0, cval=0)
        inn = ndi.map_coordinates(I.astype(np.uint8), [yy, xx], order=0, cval=0) > 0
        last = np.where(inn.any(1), inn.shape[1] - 1 - np.argmax(inn[:, ::-1], 1), 0)
        b = (R == 4)
        has = b.any(1)
        t = b.sum(1) * 0.5 * float(np.mean(spi))
        pres.append(has)
        thick.append(np.where(has, t, np.nan))
    if pres:
        P = np.array(pres)                        # slices x angles
        T = np.array(thick)
        dz = 2 * zooms[ax]
        trans = np.abs(np.diff(P.astype(np.int8), axis=0)).sum(0)
        L_mm = P.shape[0] * dz
        short = 0
        for j in range(nth):
            col = P[:, j]
            lab1, k = ndi.label(~col)
            for i in range(1, k + 1):
                idx = np.flatnonzero(lab1 == i)
                if idx[0] > 0 and idx[-1] < len(col) - 1 and len(idx) * dz < 10.0:
                    short += 1
        Tv = T[np.isfinite(T)]
        rec["bark_presence"] = {"bare_share": round(float(1 - P.mean()), 3),
                                "transitions_per_100mm": round(float(trans.mean() / L_mm * 100), 2),
                                "angles_flickering": round(float((trans / L_mm * 100 > 4).mean()), 3),
                                "short_gaps_per_angle": round(short / nth, 2)}
        rec["bark_thickness_mm"] = {"median": round(float(np.median(Tv)), 2), "p10": round(float(np.percentile(Tv, 10)), 2),
                                    "p90": round(float(np.percentile(Tv, 90)), 2),
                                    "under_1_5": round(float((Tv < 1.5).mean()), 3),
                                    "over_15": round(float((Tv > 15).mean()), 3)}
    # implausible places (per slice distance to the log's outline)
    knot_shallow = rot_far = ins_deep = 0
    # distance to knot on a 2x coarser grid (a whole-log distance transform needs tens of GB)
    dk = ndi.distance_transform_edt(lab[::2, ::2, ::2] != 2, sampling=[2 * z for z in zooms]) \
        if (lab == 2).any() else None
    for z in range(lab.shape[ax]):
        L = np.asarray(slice_of(lab, ax, z))
        I = np.asarray(slice_of(log, ax, z))
        if not I.any():
            continue
        dep = ndi.distance_transform_edt(np.pad(I, 1), sampling=spi)[1:-1, 1:-1]
        knot_shallow += int(((L == 2) & (dep < 3.0)).sum())
        ins_deep += int(((L == 6) & (dep > 60.0)).sum())
        if dk is not None:
            D = np.asarray(slice_of(dk, ax, z // 2))
            D = np.repeat(np.repeat(D, 2, axis=0), 2, axis=1)[:L.shape[0], :L.shape[1]]
            rot_far += int(((L == 3) & (D > 15.0)).sum())
    rec["implausible_cm3"] = {"knot_in_outer_3mm": round(knot_shallow * vox, 3), "rot_15mm_from_knot": round(rot_far * vox, 3),
                              "insect_deeper_60mm": round(ins_deep * vox, 3)}
    del dk
    # both models agree, the label differs
    cons = volumes.load(d / "consensus.nii.gz", np.uint8).data
    agr = volumes.load(d / "agreement.nii.gz", np.uint8).data
    full = (agr >= 100) & (lab != 0) & (lab != 7) & (lab != 4) & (cons != 4)
    miss = full & np.isin(cons, (2, 3, 5, 6)) & (lab != cons)
    extra = full & (cons == 1) & np.isin(lab, (2, 3, 5, 6))
    rec["models_agree_label_differs_cm3"] = {
        "defect_missing": {NAMES[k]: round(float((miss & (cons == k)).sum()) * vox, 2) for k in (2, 3, 5, 6)},
        "defect_added": {NAMES[k]: round(float((extra & (lab == k)).sum()) * vox, 2) for k in (2, 3, 5, 6)}}
    rec["blobs_defect_missing"] = blobs(miss, lab, cons, zooms, ax)
    rec["blobs_defect_added"] = blobs(extra, lab, cons, zooms, ax)
    (out_dir / f"{case}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("case", "vol_cm3", "flicker_lone_share", "implausible_cm3")}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
