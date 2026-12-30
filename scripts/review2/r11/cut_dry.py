"""Dry run of reconcile.galleries_cut_across on the released labels (round 11, laptop).

    CT_DIR=data/release_ct python cut_dry.py LABELS.seg.nrrd CASE DECISIONS.json OUT_DIR

DECISIONS.json: the author's insect/crack component decisions with their boxes (exported from the cluster). On the
laptop the build's exact masks are not at hand, so *spare* is the boxes of the author's decisions that make a component
Crack, and *keep* a 5 mm x 20-slice neighbourhood of every author pin whose target is Crack. Writes OUT_DIR/<case>.json
with the counts and every changed piece (point, voxels, z extent).
"""
import json
import sys
from pathlib import Path

import os

import nibabel as nib
import nrrd
import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import background
from wood_seg.annotation import pins as P
from wood_seg.annotation import reconcile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins_near import pin_points  # noqa: E402


def main(lab_path, case, dec_path, out_dir):
    L, h = nrrd.read(str(lab_path))
    L = np.asarray(L, np.uint8)
    zooms = [float(abs(h["space directions"][a][a])) for a in range(3)]
    spare = np.zeros(L.shape, bool)
    for d in json.loads(Path(dec_path).read_text()):
        if d["key"].split("|")[0] != case or str(d["to"]) != "5" or not d["bbox"]:
            continue
        (a0, a1), (b0, b1), (c0, c1) = d["bbox"]
        spare[a0:a1 + 1, b0:b1 + 1, c0:c1 + 1] |= L[a0:a1 + 1, b0:b1 + 1, c0:c1 + 1] == 5
    keep = np.zeros(L.shape, bool)
    r = int(round(5 / zooms[0]))
    for pin in P.load(case):
        if pin.get("target") != "Crack":
            continue
        for x, y, z in pin_points(pin).round().astype(int):
            keep[max(x - r, 0):x + r + 1, max(y - r, 0):y + r + 1, max(z - 20, 0):z + 21] = True
    C = np.asarray(nib.load(str(Path(os.environ["CT_DIR"]) / f"{case}_0000.nii.gz")).dataobj)
    thr = float(background.air_threshold(C))
    out, st = reconcile.galleries_cut_across(L, zooms, 2, keep=keep, spare=spare, ct=C, thr=thr)
    del C, keep, spare
    ch = (out != L)
    pieces = []
    bb = ndi.find_objects(ch.astype(np.uint8))
    if bb and bb[0] is not None:
        b0 = bb[0]
        lab, n = ndi.label(ch[b0], np.ones((3, 3, 3), bool))
    else:
        b0, lab = None, None
    for i, o in enumerate(ndi.find_objects(lab) if lab is not None else [], start=1):
        p = np.argwhere(lab[o] == i) + [s.start for s in o] + [s.start for s in b0]
        mid = p[len(p) // 2]
        pieces.append({"point": [int(v) for v in mid], "vox": int(len(p)), "to": int(out[tuple(mid)]),
                       "z_mm": round((o[2].stop - o[2].start) * zooms[2], 1)})
    vox = float(np.prod(zooms))
    doc = {"case": case, "thr": round(thr), "stats": st, "cm3": round(st["voxels"] * vox / 1e3, 3), "pieces": pieces}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / f"{case}.json").write_text(json.dumps(doc))
    print(case, st, doc["cm3"], "cm3", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
