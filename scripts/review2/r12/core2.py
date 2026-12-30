"""DUB_36 round 12, core step 2: Crack within CYL_MM of the log's axis below Z_END -> Rot, and crack pieces under
SMALL_CM3 with at least half their voxels there (the heart checks through the piths and the cavities beside the rot
that held no rot, so the hull missed them). In place on npy/DUB_36_r12.npy."""
import numpy as np
from scipy import ndimage as ndi
import sys; sys.path.insert(0, ".")
from pieces import components
CYL_MM, Z_END, SMALL_CM3 = 45.0, 1200, 2.0
L = np.load("../npy/DUB_36_r12.npy")
v = 0.7558594 ** 2 * 0.4 / 1e3
xyz = np.argwhere(L == 5)
inc = np.zeros(len(xyz), bool)
for z in np.unique(xyz[:, 2]):
    if z >= Z_END: continue
    l = L[:, :, z]; m = (l > 0) & (l < 7)
    cx, cy = ndi.center_of_mass(m)
    s = xyz[:, 2] == z
    inc[s] = np.hypot(xyz[s, 0] - cx, xyz[s, 1] - cy) * 0.7558594 <= CYL_MM
n, pl = components(xyz.astype(np.int64), L.shape)
size = np.bincount(pl, minlength=n); ins = np.bincount(pl, weights=inc, minlength=n)
whole = (size * v < SMALL_CM3) & (ins >= 0.5 * size)
take = inc | whole[pl]
L[tuple(xyz[take].T)] = 3
np.save("../npy/DUB_36_r12.npy", L)
print("crack->rot", int(take.sum()), round(take.sum() * v, 2), "cm3")
