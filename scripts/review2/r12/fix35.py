"""DUB_35 round 12: the decayed knot under the surface (z540-980) whose rot was segmented in patches (the author:
'invalid not fully segmented rot in the middle'). In BOX, Knot/wood/crack whose CT smoothed over 1 voxel is below
DARK (wood's 5th percentile is -216, sound knot +140..+240) and that is connected to the rot within GROW_MM -> Rot;
holes up to HOLE_MM2 enclosed by rot in a cross-section -> Rot. Writes npy/DUB_35_r12.npy."""
import numpy as np
from scipy import ndimage as ndi
BOX = (slice(140, 340), slice(25, 235), slice(540, 980))
DARK, GROW_MM, HOLE_MM2 = -200.0, 6.0, 40.0
SP = (0.6777344, 0.6777344, 0.4)
ct = np.load("../npy/DUB_35_ct.npy", mmap_mode="r"); L = np.load("../npy/DUB_35_lab.npy")
c = ndi.gaussian_filter(np.asarray(ct[BOX]).astype(np.float32), 1.0)
l = L[BOX].copy()
seed = l == 3
near = ndi.distance_transform_edt(~seed, sampling=SP) <= GROW_MM
cand = np.isin(l, (1, 2, 5)) & (c < DARK) & near
lb, n = ndi.label(cand | seed, np.ones((3, 3, 3), bool))
ok = np.zeros(n + 1, bool); ok[np.unique(lb[seed])] = True; ok[0] = False
add = ok[lb] & cand
l[add] = 3
maxpx = HOLE_MM2 / (SP[0] * SP[1]); filled = 0
for k in range(l.shape[2]):
    r = l[:, :, k] == 3
    if not r.any(): continue
    h = ndi.binary_fill_holes(r) & ~r
    hl, m = ndi.label(h)
    if m:
        small = np.bincount(hl.ravel()) <= maxpx; small[0] = False
        f = small[hl] & np.isin(l[:, :, k], (1, 2, 5))
        l[:, :, k][f] = 3; filled += int(f.sum())
L[BOX] = l
np.save("../npy/DUB_35_r12.npy", L)
v = np.prod(SP) / 1e3
print("grown", int(add.sum()), round(add.sum() * v, 2), "cm3; holes", filled, round(filled * v, 2), "cm3; from", {k: int(((L[BOX] == 3) & (np.load('../npy/DUB_35_lab.npy', mmap_mode='r')[BOX] == k)).sum()) for k in (1, 2, 5)})
# pass 2: the speckle of mid-grey tissue inside the decayed region (closing of the rot over CLOSE_PX in each slice)
CLOSE_PX, MID = 3, -120.0
L = np.load("../npy/DUB_35_r12.npy"); l = L[BOX].copy(); n2 = 0
y, x = np.ogrid[-CLOSE_PX:CLOSE_PX + 1, -CLOSE_PX:CLOSE_PX + 1]; dk = x * x + y * y <= CLOSE_PX * CLOSE_PX
for k in range(l.shape[2]):
    r = l[:, :, k] == 3
    if r.sum() < 30: continue
    cl = ndi.binary_fill_holes(ndi.binary_closing(np.pad(r, 5), dk)[5:-5, 5:-5])
    f = cl & ~r & np.isin(l[:, :, k], (1, 2)) & (c[:, :, k] < MID)
    l[:, :, k][f] = 3; n2 += int(f.sum())
L[BOX] = l; np.save("../npy/DUB_35_r12.npy", L); print("pass 2", n2, round(n2 * v, 2), "cm3")
# pass 3: rot over sound tissue (the start of the pocket, z560-700: the closed region of the Rot click p1 holds the
# bright knot between two thin dark crescents). Rot whose CT smoothed over 1 voxel is above SOUND -> Knot where the
# cross-section's knot (filled) covers it, else Healthy wood. Rot is decayed tissue only.
SOUND = -40.0
L = np.load("../npy/DUB_35_r12.npy"); l = L[BOX].copy(); n3 = {2: 0, 1: 0}
for k in range(l.shape[2]):
    r = l[:, :, k] == 3
    if not r.any(): continue
    knot = ndi.binary_fill_holes(ndi.binary_closing((l[:, :, k] == 2) | r, iterations=2)) & ndi.binary_dilation(l[:, :, k] == 2, iterations=25)
    s = r & (c[:, :, k] > SOUND)
    s = ndi.binary_opening(s, np.ones((2, 2), bool))            # whole patches, not single bright voxels in decay
    l[:, :, k][s & knot] = 2; l[:, :, k][s & ~knot] = 1
    n3[2] += int((s & knot).sum()); n3[1] += int((s & ~knot).sum())
L[BOX] = l; np.save("../npy/DUB_35_r12.npy", L); print("pass 3 rot->knot/wood", n3, round(sum(n3.values()) * v, 2), "cm3")
# pass 4: Healthy wood enclosed by the knot and its rot in a cross-section (holes up to 400 mm2) -> Rot if darker than
# SOUND, else Knot
L = np.load("../npy/DUB_35_r12.npy"); l = L[BOX].copy(); n4 = {2: 0, 3: 0}; maxpx = 400 / (SP[0] * SP[1])
for k in range(l.shape[2]):
    kr = np.isin(l[:, :, k], (2, 3))
    if not (l[:, :, k] == 3).any(): continue
    h = ndi.binary_fill_holes(kr) & ~kr
    hl, m = ndi.label(h)
    if not m: continue
    small = np.bincount(hl.ravel()) <= maxpx; small[0] = False
    w = small[hl] & (l[:, :, k] == 1)
    d = w & (c[:, :, k] < SOUND); s = w & ~d
    l[:, :, k][d] = 3; l[:, :, k][s] = 2; n4[3] += int(d.sum()); n4[2] += int(s.sum())
L[BOX] = l; np.save("../npy/DUB_35_r12.npy", L); print("pass 4 enclosed wood ->", n4, round(sum(n4.values()) * v, 2), "cm3")
