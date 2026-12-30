"""Connected pieces of a sparse mask without a full-size label volume (26-connected), with shape statistics.

python pieces.py CASE mask.npy values out.npz   (values: comma list of mask values that form the pieces, e.g. 1,2)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

R = Path(__file__).resolve().parents[1]


def components(xyz, shape):
    flat = np.ravel_multi_index(xyz.T, shape).astype(np.int64)
    order = np.argsort(flat)
    flat_s = flat[order]
    rows, cols = [], []
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]
    for o in offs:
        q = xyz + np.array(o)
        ok = np.all((q >= 0) & (q < np.array(shape)), 1)
        qf = np.full(len(q), -1, np.int64)
        qf[ok] = np.ravel_multi_index(q[ok].T, shape)
        pos = np.searchsorted(flat_s, qf)
        pos = np.clip(pos, 0, len(flat_s) - 1)
        hit = ok & (flat_s[pos] == qf)
        rows.append(np.nonzero(hit)[0])
        cols.append(order[pos[hit]])
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    g = coo_matrix((np.ones(len(r), bool), (r, c)), shape=(len(xyz), len(xyz)))
    n, lab = connected_components(g, directed=False)
    return n, lab


if __name__ == "__main__":
    case, mp, vals, out = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(",")], sys.argv[4]
    M = np.load(mp, mmap_mode="r")
    xyz = []
    for z0 in range(0, M.shape[2], 128):
        b = np.asarray(M[:, :, z0:z0 + 128])
        p = np.argwhere(np.isin(b, vals))
        p[:, 2] += z0
        xyz.append(p)
    xyz = np.concatenate(xyz).astype(np.int64)
    n, lab = components(xyz, M.shape)
    np.savez_compressed(out, xyz=xyz.astype(np.int16), lab=lab.astype(np.int32), n=n)
    print(len(xyz), "voxels", n, "pieces")
