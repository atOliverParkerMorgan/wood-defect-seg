"""Background / healthy-wood probe: where labels disagree with the CT's log geometry. Measures only.

python bg_probe.py log <index>     one of the 31 case folders (final labels + bark layer)
python bg_probe.py gold <index>    one of the 21 annotated parts (gold v2 + gold bark layer)
Writes ~/final_run/bg_probe/<name>.json and <name>_slices.npz.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import scan_range, volumes
from wood_seg.annotation.bark.pipeline import slice_of
from wood_seg.annotation.bark.surface import STRUCT8, MIN_LOG_VOXELS, _envelope, air_threshold

OUT = Path.home() / "final_run" / "bg_probe"
S26 = np.ones((3, 3, 3), bool)


def geometry(ct, axis, zooms, valid):
    from skimage.morphology import convex_hull_image

    sp = np.array([z for i, z in enumerate(zooms) if i != axis], float)
    thr = air_threshold(ct)
    env = np.zeros(ct.shape, bool)
    hull = np.zeros(ct.shape, bool)
    mat = np.zeros(ct.shape, bool)
    for z in range(ct.shape[axis]):
        sl = np.asarray(slice_of(ct, axis, z))
        m = sl > thr
        slice_of(mat, axis, z)[...] = m
        lab, k = ndi.label(m, structure=STRUCT8)
        if not k:
            continue
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        log = ndi.binary_fill_holes(lab == int(np.argmax(sizes)))
        if log.sum() < MIN_LOG_VOXELS:
            continue
        slice_of(env, axis, z)[...] = _envelope(log, sp, 5.0)
        slice_of(hull, axis, z)[...] = convex_hull_image(log)
    return thr, env, hull, mat


def comp_sizes(mask, max_n=200000):
    lab, k = ndi.label(mask, S26)
    if not k:
        return lab, k, np.zeros(1, np.int64)
    return lab, k, np.bincount(lab.ravel())


def hist(sizes_mm3, edges=(0, 1, 10, 100, 1000, 1e4, 1e5, 1e6, 1e12)):
    h, _ = np.histogram(sizes_mm3, bins=edges)
    vol = [float(sizes_mm3[(sizes_mm3 >= a) & (sizes_mm3 < b)].sum()) for a, b in zip(edges[:-1], edges[1:])]
    return {"edges_mm3": list(edges[:-1]), "n": h.tolist(), "mm3": vol}


def probe(name, ct, labels, layer, zooms, axis, valid, extra_labels=None):
    t0 = time.time()
    vox = float(np.prod(zooms))
    s, e = valid
    sel = [slice(None)] * 3
    sel[axis] = slice(s, e)
    sel = tuple(sel)
    thr, env, hull, mat = geometry(ct, axis, zooms, valid)
    doc = {"name": name, "thr": thr, "valid": [s, e], "zooms": list(zooms), "axis": axis, "shape": list(ct.shape)}

    def crosstab(lab):
        L = lab[sel].astype(np.int64)
        E, H, M = env[sel], hull[sel], mat[sel]
        Y = layer[sel].astype(np.int64) if layer is not None else np.zeros_like(L)
        key = ((L * 4 + Y) * 2 + E) * 2 + M
        c = np.bincount(key.ravel(), minlength=8 * 4 * 4)
        out = {}
        for li in range(8):
            for yi in range(4):
                for ei in range(2):
                    for mi in range(2):
                        n = int(c[((li * 4 + yi) * 2 + ei) * 2 + mi])
                        if n:
                            out[f"L{li}_Y{yi}_E{ei}_M{mi}"] = round(n * vox / 1e3, 3)   # cm3
        hc = np.bincount((L * 2 + H).ravel(), minlength=16)
        out["off_hull_cm3"] = {str(li): round(int(hc[li * 2]) * vox / 1e3, 3) for li in range(8) if hc[li * 2]}
        return out

    def specks(lab):
        L = lab[sel]
        res = {}
        # wood/knot islands: components of {1,2}; all but the largest
        lab_w, k, sizes = comp_sizes(np.isin(L, (1, 2)))
        if k:
            sz = sizes[1:] * vox
            big = int(np.argmax(sz))
            others = np.delete(sz, big)
            res["wood_main_mm3"] = float(sz[big])
            res["wood_islands"] = hist(others)
            # islands off the envelope vs inside
            off = np.bincount(lab_w[~env[sel]].ravel(), minlength=k + 1)[1:] * vox
            isl = np.ones(k, bool)
            isl[big] = False
            res["islands_mostly_off_env_mm3"] = float(sz[isl & (off >= 0.5 * sz)].sum())
            res["islands_mostly_off_env_n"] = int((isl & (off >= 0.5 * sz)).sum())
        del lab_w
        # background holes: components of 0 that do not touch the volume border
        bg = L == 0
        lab_b, k, sizes = comp_sizes(bg)
        if k:
            border = np.zeros(k + 1, bool)
            for ax in range(3):
                for idx in (0, -1):
                    sl = [slice(None)] * 3
                    sl[ax] = idx
                    border[np.unique(lab_b[tuple(sl)])] = True
            border[0] = False
            # the outer air may not reach the border inside the valid range (e.g. through label 7) -> largest is outer
            border[int(np.argmax(np.where(np.arange(k + 1) > 0, sizes, 0)))] = True
            inner = ~border
            inner[0] = False
            sz = sizes * vox
            res["bg_holes"] = hist(sz[inner])
            matn = np.bincount(lab_b[mat[sel]].ravel(), minlength=k + 1) * vox
            res["bg_holes_material_mm3"] = float(matn[inner].sum())
            res["bg_holes_total_mm3"] = float(sz[inner].sum())
            # thickness of holes > 100 mm3
            big = np.flatnonzero(inner & (sz >= 100))
            th = []
            objs = ndi.find_objects(lab_b)
            for i in big[:200]:
                o = objs[i - 1]
                m = lab_b[o] == i
                d = ndi.distance_transform_edt(m, sampling=zooms)
                th.append([round(float(sz[i]), 1), round(2 * float(d.max()), 1), round(float(matn[i] / sz[i]), 2)])
            res["bg_holes_big"] = sorted(th, reverse=True)[:60]
        del lab_b
        return res

    def voids(lab):
        L = lab[sel]
        v = env[sel] & ~mat[sel]
        lab_v, k, sizes = comp_sizes(v)
        res = {"void_cm3": round(float(v.sum()) * vox / 1e3, 3)}
        if not k:
            return res
        cnt = np.zeros((k + 1, 8), np.int64)
        for c in range(8):
            cnt[:, c] = np.bincount(lab_v[L == c].ravel(), minlength=k + 1)
        objs = ndi.find_objects(lab_v)
        sz = sizes * vox
        rows = []
        for i in np.argsort(-sizes[1:])[:150] + 1:
            if sz[i] < 10:
                break
            o = objs[i - 1]
            m = lab_v[o] == i
            d = ndi.distance_transform_edt(m, sampling=zooms)
            # does the void touch the envelope's outside (open to the surface)?
            dil = ndi.binary_dilation(m, S26)
            open_ = bool((dil & ~env[sel][o]).any())
            rows.append({"mm3": round(float(sz[i]), 1), "thick_mm": round(2 * float(d.max()), 1), "open": open_,
                         "lab_mm3": {str(c): round(float(cnt[i, c] * vox), 1) for c in range(8) if cnt[i, c]},
                         "c": [int((a.start + a.stop) // 2) + (s if ax == axis else 0) for ax, a in enumerate(o)]})
        res["by_label_cm3"] = {str(c): round(float(cnt[1:, c].sum() * vox / 1e3), 3) for c in range(8)}
        res["largest"] = rows
        return res

    doc["crosstab"] = crosstab(labels)
    doc["specks"] = specks(labels)
    doc["voids"] = voids(labels)
    if extra_labels is not None:
        doc["pred_crosstab"] = crosstab(extra_labels)
        doc["pred_specks"] = specks(extra_labels)
    # wood intensity: labelled wood, and wood on material inside the envelope
    w_all = labels == 1
    samp = lambda m: np.asarray(ct[m])[:: max(int(m.sum()) // 2_000_000, 1)].astype(np.float64)
    a = samp(w_all)
    b = samp(w_all & env & mat)
    doc["wood_stats_labels"] = [float(np.median(a)), float(np.subtract(*np.percentile(a, [75, 25])))] if a.size else None
    doc["wood_stats_material"] = [float(np.median(b)), float(np.subtract(*np.percentile(b, [75, 25])))] if b.size else None

    # slices to look at: evenly spaced, worst wood-off-envelope, worst background-in-material
    n = ct.shape[axis]
    inpl = tuple(i for i in range(3) if i != axis)
    off = (np.isin(labels, (1, 2)) & ~env).sum(axis=inpl)
    bgm = ((labels == 0) & env & mat).sum(axis=inpl)
    picks = set(int(x) for x in np.linspace(s, e - 1, 5).round())
    picks |= set(int(x) for x in np.argsort(-off)[:3] if off[x] > 0)
    picks |= set(int(x) for x in np.argsort(-bgm)[:2] if bgm[x] > 0)
    picks = sorted(picks)
    dump = {"z": np.array(picks), "off_profile": off.astype(np.int32), "bgm_profile": bgm.astype(np.int32)}
    for j, z in enumerate(picks):
        dump[f"ct_{j}"] = np.asarray(slice_of(ct, axis, z)).astype(np.int16)
        dump[f"lab_{j}"] = np.asarray(slice_of(labels, axis, z)).astype(np.uint8)
        if extra_labels is not None:
            dump[f"pred_{j}"] = np.asarray(slice_of(extra_labels, axis, z)).astype(np.uint8)
        if layer is not None:
            dump[f"layer_{j}"] = np.asarray(slice_of(layer, axis, z)).astype(np.uint8)
        dump[f"env_{j}"] = np.asarray(slice_of(env, axis, z))
    # two longitudinal planes through the median centre
    cz = np.argwhere(np.asarray(slice_of(env, axis, (s + e) // 2)))
    if cz.size:
        r0, c0 = (int(x) for x in cz.mean(axis=0))
        for tag, fix_ax, pos in (("lr", inpl[0], r0), ("lc", inpl[1], c0)):
            idx = [slice(None)] * 3
            idx[fix_ax] = pos
            idx = tuple(idx)
            dump[f"ct_{tag}"] = np.asarray(ct[idx]).astype(np.int16)
            dump[f"lab_{tag}"] = np.asarray(labels[idx]).astype(np.uint8)
            dump[f"env_{tag}"] = np.asarray(env[idx])
    np.savez_compressed(OUT / f"{name}_slices.npz", **dump)
    doc["seconds"] = round(time.time() - t0, 1)
    return doc


def main():
    kind, i = sys.argv[1], int(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    if kind == "log":
        root = Path("data/annotation/cases")
        case_dir = sorted(p for p in root.iterdir() if (p / "meta.json").exists())[i]
        meta = json.loads((case_dir / "meta.json").read_text())
        name = case_dir.name
        ctv = volumes.load(meta["ct"])
        labels = volumes.load(case_dir / "final" / f"{name}.nii.gz", np.uint8).data
        lp = case_dir / "bark" / "layer.nii.gz"
        layer = volumes.load(lp, np.uint8).data if lp.exists() else None
        rng = scan_range.load_doc(case_dir)
        valid = scan_range.effective_range(rng, name) if rng else (0, ctv.data.shape[int(meta["axis"])])
        doc = probe(name, ctv.data, labels, layer, ctv.zooms, int(meta["axis"]), valid)
        doc["meta_wood"] = meta.get("wood")
    else:
        parts = sorted(p.name[:-len(".nii.gz")] for p in Path("data/raw/labels_bark_v2").glob("*.nii.gz"))
        name = parts[i]
        ctv = volumes.load(f"data/raw/images/{name}_0000.nii.gz")
        labels = volumes.load(f"data/raw/labels_bark_v2/{name}.nii.gz", np.uint8).data
        lp = Path(f"data/annotation/gold_bark/{name}/bark/layer.nii.gz")
        layer = volumes.load(lp, np.uint8).data if lp.exists() else None
        axis = volumes.infer_log_axis(ctv.data.shape, ctv.zooms)
        # held-out consensus of the two voters, postprocessed as in the pipeline, with the bark layer
        from wood_seg import config
        from wood_seg.annotation import consensus
        from wood_seg.annotation.bark.layer import apply_layer
        from wood_seg.annotation.cli import _held_out_prediction
        from wood_seg.postprocessing.rules import postprocess

        vs = [postprocess(volumes.load(_held_out_prediction(sp, name), np.uint8).data)[0]
              for sp in ("d2:e02_baseline", "d11:e02_baseline")]
        cons, _ = consensus.majority_vote(vs, config.NUM_CLASSES)
        del vs
        if layer is not None:
            cons = apply_layer(cons, layer, name)
        doc = probe("gold_" + name, ctv.data, labels, layer, ctv.zooms, axis, (0, ctv.data.shape[axis]),
                    extra_labels=cons)
    (OUT / f"{doc['name']}.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc[k] for k in ("name", "seconds", "thr")}))


if __name__ == "__main__":
    main()
