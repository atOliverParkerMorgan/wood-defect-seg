"""DUB_28 z~950-1175: a dead branch stub (own rings, radial splits, ~100 HU darker than the wood round it) that grows out of the
rotten knot. It was Wood with patches of Bark. The stub = the solid of its grey level joined to its middle, cut off at the bright
wood; its splits keep Crack, rot and insect are not touched. python stub28.py OUT (LABDIR: the current state)"""
import os, sys
from pathlib import Path
import nibabel as nib, numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import random_walker
sys.path.insert(0, str(Path(__file__).parent)); from steps_view import R, LAB
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
o = (205, 75, 940); g = (slice(o[0], 335), slice(o[1], 215), slice(o[2], 1190))
im = nib.load(str(LAB / "DUB_28.nii.gz")); sp = np.array(im.header.get_zooms()[:3], float); L = np.asarray(im.dataobj[g]).astype(np.uint8)
ct = np.load(R / "npy/DUB_28_ct.npy", mmap_mode="r")[g].astype(np.float32)
sm = ndi.gaussian_filter(np.clip(ct, -600, 300), 1.6 / sp); solid = ndi.binary_opening(ct > -450, iterations=1)
print("centre", sm[275 - o[0], 140 - o[1], 1090 - o[2]], "wood", np.median(sm[(L == 1) & solid]), "knot", np.median(sm[L == 2]))
core = solid & (sm > -260) & (sm < -60); core = ndi.binary_erosion(core, iterations=3); c, n = ndi.label(core)
k = c[275 - o[0], 140 - o[1], 1090 - o[2]]; print("core id", k, "size", int((c == k).sum()) if k else 0)
if not k:
    s = np.bincount(c.ravel()); s[0] = 0; k = int(s.argmax())
q = np.argwhere(c == k) + o; print("core box", q.min(0), q.max(0))
sd = np.zeros(L.shape, np.int32); sd[c == k] = 1; sd[solid & (sm > 10)] = 2; sd[~solid] = -1; h = (slice(None, None, 2),) * 3
p = random_walker(sm[h] / 60, sd[h], beta=60, mode="cg_j", tol=1e-3, spacing=2 * sp, return_full_prob=True)[0]
p = np.nan_to_num(p).repeat(2, 0).repeat(2, 1).repeat(2, 2)[:L.shape[0], :L.shape[1], :L.shape[2]]
m = (p > .5) & solid; m = ndi.binary_closing(ndi.binary_opening(m, iterations=2), iterations=2) & (ct > -450); c, n = ndi.label(m); k = np.bincount(c[(c > 0)]).argmax(); m = c == k
ch = m & np.isin(L, [0, 1, 4]); x, y, z = np.nonzero(ch); print("to knot", len(x), {int(a): int(b) for a, b in zip(*np.unique(L[ch], return_counts=True))}, "z", z.min() + o[2], z.max() + o[2])
np.savez_compressed(out / "DUB_28.npz", x=(x + o[0]).astype(np.uint16), y=(y + o[1]).astype(np.uint16), z=(z + o[2]).astype(np.uint16), to=np.full(len(x), 2, np.uint8), was=L[ch])
