"""Material pieces outside the log envelope, per slice: bark-layer fragments (layer BARK) and the rest (cradle...).

python frag_probe.py log|gold <index>  ->  ~/final_run/frag_probe/<name>.json
A piece is a 2-D connected component (8-conn) of material outside the envelope with area >= 50 mm2.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path.home() / "final_run"))
from bg_probe import geometry  # noqa: E402

from wood_seg.annotation import scan_range, volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402

OUT = Path.home() / "final_run" / "frag_probe"
MIN_MM2 = 50.0


def run(name, ct, labels, layer, zooms, axis, valid):
    sp = np.array([z for i, z in enumerate(zooms) if i != axis], float)
    px = float(np.prod(sp))
    thr, env, hull, mat = geometry(ct, axis, zooms, valid)
    pieces = []
    for z in range(valid[0], valid[1]):
        m = np.asarray(slice_of(mat, axis, z)) & ~np.asarray(slice_of(env, axis, z))
        if not m.any():
            continue
        lab, k = ndi.label(m, np.ones((3, 3), bool))
        areas = np.bincount(lab.ravel())[1:] * px
        big = np.flatnonzero(areas >= MIN_MM2) + 1
        if not big.size:
            continue
        e = np.asarray(slice_of(env, axis, z))
        dist = ndi.distance_transform_edt(~e, sampling=sp)
        L = np.asarray(slice_of(labels, axis, z))
        Y = np.asarray(slice_of(layer, axis, z)) if layer is not None else np.zeros_like(L)
        C = np.asarray(slice_of(ct, axis, z))
        log_med = float(np.median(C[e & (C > thr)])) if (e & (C > thr)).any() else float("nan")
        for i in big:
            pm = lab == i
            lc = np.bincount(L[pm], minlength=8)
            yc = np.bincount(Y[pm], minlength=4)
            pieces.append({"z": z, "mm2": round(float(areas[i - 1]), 1), "dist_mm": round(float(dist[pm].min()), 1),
                           "ct_med": round(float(np.median(C[pm])), 0), "log_med": round(log_med, 0),
                           "lab": lc.tolist(), "layer": yc.tolist(),
                           "c": [int(x) for x in np.argwhere(pm).mean(axis=0)]})
    vox = float(np.prod(zooms))
    # group: per piece kind
    frag_bark = [p for p in pieces if p["layer"][2] >= 0.5 * sum(p["layer"])]
    other = [p for p in pieces if p not in frag_bark]
    big_frag = [p for p in frag_bark if p["mm2"] >= 400]
    doc = {"name": name, "thr": thr, "n_pieces": len(pieces),
           "frag_bark_cm3": round(sum(p["mm2"] for p in frag_bark) * zooms[axis] / 1e3, 2),
           "big_frag_cm3": round(sum(p["mm2"] for p in big_frag) * zooms[axis] / 1e3, 2),
           "big_frag_slices": sorted({p["z"] for p in big_frag}),
           "other_cm3": round(sum(p["mm2"] for p in other) * zooms[axis] / 1e3, 2),
           "other_wood_cm3": round(sum(p["lab"][1] + p["lab"][2] for p in other) * vox / 1e3, 2),
           "frag_wood_cm3": round(sum(p["lab"][1] + p["lab"][2] for p in frag_bark) * vox / 1e3, 2),
           "pieces": pieces[:4000]}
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
        doc = run(name, ctv.data, labels, layer, ctv.zooms, int(meta["axis"]), valid)
    else:
        parts = sorted(p.name[:-len(".nii.gz")] for p in Path("data/raw/labels_bark_v2").glob("*.nii.gz"))
        name = parts[i]
        ctv = volumes.load(f"data/raw/images/{name}_0000.nii.gz")
        labels = volumes.load(f"data/raw/labels_bark_v2/{name}.nii.gz", np.uint8).data
        lp = Path(f"data/annotation/gold_bark/{name}/bark/layer.nii.gz")
        layer = volumes.load(lp, np.uint8).data if lp.exists() else None
        axis = volumes.infer_log_axis(ctv.data.shape, ctv.zooms)
        doc = run("gold_" + name, ctv.data, labels, layer, ctv.zooms, axis, (0, ctv.data.shape[axis]))
    (OUT / f"{doc['name']}.json").write_text(json.dumps(doc))
    print(json.dumps({k: doc[k] for k in ("name", "n_pieces", "frag_bark_cm3", "big_frag_cm3", "other_cm3")}))


if __name__ == "__main__":
    main()
