"""Round 14: defect pieces that rounds 12-14 took from the class the author had pinned or drawn there. python undone.py PINS_DIR OUT_DIR
Every final-stage voxel edit c12-/c13- is chained per log (first `was`, last `to`). A connected piece of Knot, Rot, Crack or Insect that lost its
class and holds at least MIN of the author's points of that class (one point where the author made a single click) is listed and written as
an edit that gives it back, OUT/<log>.npz. Bark and wood lines are not handled: there a point is a place on an edge, not a piece."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[3]; NAME = {0: "bg", 1: "wood", 2: "knot", 3: "rot", 4: "bark", 5: "crack", 6: "insect", 7: "ign"}
def chain(files):
    first, last = {}, {}
    K, T, W = [], [], []
    for f in files:
        d = np.load(f); K.append((d["x"].astype(np.int64) << 32) | (d["y"].astype(np.int64) << 16) | d["z"].astype(np.int64)); T.append(np.asarray(d["to"], np.uint8)); W.append(np.asarray(d["was"], np.uint8))
    k, t, w = map(np.concatenate, (K, T, W)); o = np.argsort(k, kind="stable"); k, t, w = k[o], t[o], w[o]; a = np.r_[True, k[1:] != k[:-1]]; b = np.r_[k[1:] != k[:-1], True]
    return np.column_stack([k[a] >> 32, (k[a] >> 16) & 0xFFFF, k[a] & 0xFFFF]).astype(int), w[a], t[b]
def pieces(p, was, to, pins):
    """(class, voxel rows, points of the author) of every changed piece that the author had marked as its old class."""
    out = []
    for k in (2, 3, 5, 6):
        m = (was == k) & (to != k) & (to != 7); q = pins[pins[:, 3] == k][:, :3]
        if not m.any() or not len(q): continue
        r = np.nonzero(m)[0]; lo = p[r].min(0); v = np.zeros(p[r].max(0) - lo + 1, bool); v[tuple((p[r] - lo).T)] = True; c, _ = ndi.label(v, np.ones((3, 3, 3))); c = c[tuple((p[r] - lo).T)]
        d, i = cKDTree(p[r]).query(q, distance_upper_bound=1.5); hit = np.bincount(c[i[np.isfinite(d)]], minlength=c.max() + 1)
        out += [(k, r[c == j], int(hit[j])) for j in np.nonzero(hit)[0]]
    return out
if __name__ == "__main__":
    pins, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); E = {}
    for e in json.loads((ROOT / "configs/edits.json").read_text())["edits"]:
        if e["id"].startswith(("c12-", "c13-")) and e["op"] == "voxels": E.setdefault(e["case"], []).append(ROOT / "configs" / e["file"])
    for case, fs in sorted(E.items(), key=lambda t: int(t[0].split("_")[1])):
        p, was, to = chain(fs); res = sorted(pieces(p, was, to, np.unique(np.load(pins / f"{case}.npz")["p"], axis=0)), key=lambda t: -t[2])
        for k, r, n in res:
            t, c = np.unique(to[r], return_counts=True); a, b = p[r].min(0), p[r].max(0)
            print(f"{case:7s} {NAME[k]:6s} -> {NAME[t[c.argmax()]]:6s} voxels {len(r):6d} points {n:4d}  x {a[0]}-{b[0]} y {a[1]}-{b[1]} z {a[2]}-{b[2]}")
        if res:
            r = np.unique(np.concatenate([q[1] for q in res])); np.savez_compressed(out / f"{case}.npz", x=p[r, 0].astype(np.uint16), y=p[r, 1].astype(np.uint16), z=p[r, 2].astype(np.uint16), to=was[r], was=to[r])
