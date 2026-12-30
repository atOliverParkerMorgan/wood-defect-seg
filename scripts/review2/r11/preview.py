"""Round 11 preview on the laptop: a released log + the gallery rule + Claude's new edits, as a seg.nrrd for Slicer.

    CT_DIR=data/release_ct python preview.py LABELS.seg.nrrd CASE DECISIONS.json EDIT_PREFIX OUT_DIR

The rule runs as in cut_dry.py (keep and spare approximated from the author's Crack pins and crack decisions), then
the edits of *CASE* in configs/edits.json whose id starts with EDIT_PREFIX (e.g. c11-), never on the keep voxels.
The header (and with it the segment names and colours) is the released file's. Writes OUT_DIR/<case>.seg.nrrd and
OUT_DIR/<case>.json with the counts. The official labels come from the cluster rebuild; this is only for looking.
"""
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import nrrd
import numpy as np

from wood_seg.annotation import background, edits, reconcile
from wood_seg.annotation import pins as P

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins_near import pin_points  # noqa: E402


def main(lab_path, case, dec_path, prefix, out_dir):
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
    del L, spare
    recs = []
    for e in edits.load(case):
        if e["id"].startswith(prefix):
            recs.append(edits.apply_one(out, C, e, zooms, keep=keep))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    nrrd.write(str(Path(out_dir) / f"{case}.seg.nrrd"), out, h, compression_level=6)
    doc = {"case": case, "cut_across": st, "edits": recs}
    (Path(out_dir) / f"{case}.json").write_text(json.dumps(doc, indent=1))
    print(case, st, [(x.get("id"), x.get("voxels")) for x in recs], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:6])
