"""One cavity, one answer. python whole13.py CASE BEFORE.nii.gz NOW.nii.gz PINS_DIR OUT
A change among Background / Rot / Crack / Insect that switches only part of a cavity leaves a cut across the log. For each
changed piece whose air meets, one slice on, air that kept the old class (>= CUT voxels at one end):
  extend  the piece is at least half of the cavity, the rest is small, the new class is a defect and no pin of the author
          asks for the old class there: the rest of the cavity follows (with the one-voxel margin of the old class)
  revert  otherwise: the piece takes its old class back
Two passes. Writes OUT/CASE.npz (x, y, z, to, was; `was` = NOW) and OUT/CASE.json."""
import json, sys
from pathlib import Path
import nibabel as nib, numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
CUT, REST, S = 12, 6000, np.ones((3, 3, 3), bool); AIRC = (0, 3, 5, 6)


OFF = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]


def groups(q, shape):
    """26-connected groups of the voxels q (n, 3), from the coordinates alone: changes are sparse, the volume is not."""
    n1, n2 = shape[1] + 2, shape[2] + 2; k = ((q[:, 0] + 1) * n1 + q[:, 1] + 1) * n2 + q[:, 2] + 1; o = np.argsort(k); k = k[o]; A, C = [], []
    for a, b, c in OFF:
        i = np.searchsorted(k, k + (a * n1 + b) * n2 + c); hit = i < len(k); hit[hit] = k[i[hit]] == (k + (a * n1 + b) * n2 + c)[hit]
        A.append(np.nonzero(hit)[0]); C.append(i[hit])
    A, C = np.concatenate(A), np.concatenate(C); n, lb = connected_components(coo_matrix((np.ones(len(A), bool), (A, C)), shape=(len(k), len(k))), directed=False)
    out = np.empty(len(k), int); out[o] = lb
    return n, out


def pieces(B, M, ct):
    """(was, to, slices, mask) of every connected change among the air classes, largest first."""
    out = []; Q = np.column_stack(np.nonzero(B != M)); b, m = B[tuple(Q.T)], M[tuple(Q.T)]
    for w in AIRC:
        for t in AIRC:
            q = Q[(b == w) & (m == t)]
            if w == t or len(q) < 20: continue
            n, lb = groups(q, B.shape); o = np.argsort(lb, kind="stable"); q = q[o]; e = np.cumsum(np.bincount(lb, minlength=n))
            for a, z in zip(np.concatenate([[0], e[:-1]]), e):
                if z - a < 20: continue
                v = q[a:z]; lo = np.maximum(v.min(0) - 1, 0); g = tuple(slice(int(x), int(min(y + 2, s))) for x, y, s in zip(lo, v.max(0), B.shape))
                k = np.zeros([s.stop - s.start for s in g], bool); k[tuple((v - lo).T)] = True; out.append((w, t, g, k))
    return sorted(out, key=lambda p: (-int(p[3].sum()), [s.start for s in p[2]]))


def cut(m, g, w, M, air):
    a = m & air[g]; k = 0
    for ax in (1, -1):
        n = np.zeros_like(a)
        if ax == 1: n[:, :, 1:] = a[:, :, :-1]
        else: n[:, :, :-1] = a[:, :, 1:]
        k = max(k, int(np.count_nonzero(n & ~m & air[g] & (M[g] == w))))
    return k


def settle(B, M, ct, pins):
    M = M.copy(); air = ct < -500; log = []
    for r in range(2):
        for w, t, g, m in pieces(B, M, ct):
            k = cut(m, g, w, M, air)
            if k < CUT: continue
            G = tuple(slice(max(a.start - p, 0), a.stop + p) for a, p in zip(g, (40, 40, 150))); off = tuple(a.start - b.start for a, b in zip(g, G))
            p = np.zeros(M[G].shape, bool); p[tuple(slice(o, o + s) for o, s in zip(off, m.shape))] = m
            c, _ = ndi.label(air[G] & ((M[G] == w) | p), S); ids = np.unique(c[p & air[G]]); C = np.isin(c, ids[ids > 0])
            rest = C & ~p; n, own = int(rest.sum()), int((p & air[G]).sum())
            ok = t != 0 and w != 0 and own >= n and n <= REST
            if ok and len(pins):
                q = pins[pins[:, 3] == w][:, :3] - [a.start for a in G]; q = q[((q >= 0) & (q < C.shape)).all(1)]
                ok = not (len(q) and ndi.binary_dilation(rest, S, iterations=3)[tuple(q.T)].any())
            if ok:
                e = rest | (ndi.binary_dilation(rest, S) & (M[G] == w)); M[G][e] = t
            else:
                M[g][m] = B[g][m]
            z = np.nonzero(m)[2]
            log.append(dict(round=r, was=w, to=t, vox=int(m.sum()), cut=k, rest=n, act="extend" if ok else "revert", z=[int(z.min() + g[2].start), int(z.max() + g[2].start)],
                            at=[int(np.median(a) + s.start) for a, s in zip(np.nonzero(m), g)]))
    left = sum(cut(m, g, w, M, air) >= CUT for w, t, g, m in pieces(B, M, ct))
    return M, log, left


if __name__ == "__main__":
    case, fb, fm, pd, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
    B, N = (np.asarray(nib.load(f).dataobj).astype(np.uint8) for f in (fb, fm))
    ct = np.asarray(nib.load(json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())["ct"]).dataobj).astype(np.int16)
    f = pd / f"{case}.npz"; pins = np.load(f)["p"] if f.exists() else np.zeros((0, 4), int)
    M, log, left = settle(B, N, ct, pins)
    x, y, z = np.nonzero(M != N)
    np.savez_compressed(out / f"{case}.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16), to=M[x, y, z], was=N[x, y, z])
    (out / f"{case}.json").write_text(json.dumps(dict(case=case, left=left, log=log)))
    a = [l["act"] for l in log]; print(case, "extended", a.count("extend"), "reverted", a.count("revert"), "voxels", len(x), "cuts left", left, flush=True)
