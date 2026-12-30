"""Round 15, laptop: the places of lost15.py. python lost_places15.py DIR [min points] -> one line per place: log, number, the author's class, points, box, class now"""
import sys, glob
from collections import Counter
import numpy as np
from pathlib import Path
from scipy.cluster.hierarchy import fcluster, linkage
def places(p, dz=45, dxy=22):
    """Points of one class linked when within dxy in the section and dz along the log."""
    o = []
    for k in np.unique(p[:, 3]):
        q = p[p[:, 3] == k]; g = np.ones(len(q), int) if len(q) < 2 else fcluster(linkage(q[:, :3] / (dxy, dxy, dz), "single", "chebyshev"), 1, "distance")
        o += [q[g == i] for i in np.unique(g)]
    return sorted(o, key=lambda q: -len(q))
if __name__ == "__main__":
    m = int(sys.argv[2]) if len(sys.argv) > 2 else 3; T = 0
    for f in sorted(glob.glob(sys.argv[1] + "/*_lost.npz"), key=lambda f: int(Path(f).stem.split("_")[1])):
        c = Path(f).stem[:-5]; p = np.load(f)["p"]; G = places(p) if len(p) else []
        for i, q in enumerate(G):
            if len(q) < m: continue
            T += len(q); print(c, i, "author", int(q[0, 3]), "n", len(q), "z", sorted({int(v) for v in q[:, 2]}), "x", int(q[:, 0].min()), int(q[:, 0].max()), "y", int(q[:, 1].min()), int(q[:, 1].max()), "now", dict(Counter(q[:, 4].tolist())))
    print("points in these places", T)
