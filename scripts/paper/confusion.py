"""Voxel confusion of a model on the test parts, against the test labels and the hand labels (cluster, about a minute).

    python scripts/paper/confusion.py PRED_DIR OUT.json gold=DIR hand=DIR      (label files <part>.nii.gz)

Counts per log: rows are the reference class 0-6, columns the predicted class. Voxels with label 7 are left out."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import nibabel as nib
import numpy as np


def one(args):
    pred, ref = args
    p = np.asarray(nib.load(pred).dataobj).astype(np.uint8).ravel(order="K"); r = np.asarray(nib.load(ref).dataobj).astype(np.uint8).ravel(order="K")
    assert p.shape == r.shape, (pred, p.shape, r.shape)
    q = r < 7
    return np.bincount(r[q].astype(np.int32) * 8 + p[q], minlength=64)[:56].reshape(7, 8)[:, :7].tolist()


if __name__ == "__main__":
    pred, out = Path(sys.argv[1]), Path(sys.argv[2]); refs = dict(a.split("=") for a in sys.argv[3:]); parts = sorted(p.name for p in pred.glob("dub_*.nii.gz"))
    assert len(parts) == 21, parts
    with ProcessPoolExecutor(6) as ex:
        res = {k: dict(zip([p[:-7] for p in parts], ex.map(one, [(pred / p, Path(d) / p) for p in parts]))) for k, d in refs.items()}
    out.write_text(json.dumps(res)); print("OK", {k: len(v) for k, v in res.items()})
