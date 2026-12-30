"""Round 15: take out of an edit file what lies on an author's point of the class it would change (4 voxels in the section, 6 slices along the log). python keep15.py CASE FILE.npz"""
import sys
import numpy as np
from scipy.spatial import cKDTree
from spot15 import pins_
c, f = sys.argv[1:3]; e = dict(np.load(f)); p = pins_(c); q = np.stack([e[k].astype(float) for k in "xyz"], 1) / (4, 4, 6); drop = np.zeros(len(q), bool)
for k in np.unique(e["was"]):
    r = p[p[:, 3] == k][:, :3] / (4, 4, 6); m = e["was"] == k
    if len(r): drop[m] = cKDTree(r).query(q[m], distance_upper_bound=1)[0] <= 1
np.savez_compressed(f, **{k: v[~drop] for k, v in e.items()}); print(c, "kept back", int(drop.sum()), "of", len(drop))
