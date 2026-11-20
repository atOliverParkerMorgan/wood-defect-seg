"""Where did label a turn into b between the before state and the new final? python where.py CASE a b"""
import sys, numpy as np, nibabel as nib
from scipy import ndimage as ndi
case, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
old = np.asarray(nib.load(f"/home/morgaoli/rv6/final_before/{case}.nii.gz").dataobj)
new_img = nib.load(f"/home/morgaoli/wood-defect-seg/data/annotation/cases/{case}/final/{case}.nii.gz")
new = np.asarray(new_img.dataobj)
z = new_img.header.get_zooms()
m = (old == a) & (new == b)
print(case, a, "->", b, int(m.sum()), "vox", round(m.sum() * np.prod(z) / 1000, 3), "cm3, zooms", z)
lab, n = ndi.label(m, np.ones((3, 3, 3)))
sz = np.bincount(lab.ravel())[1:]
order = np.argsort(-sz)[:12]
sl = ndi.find_objects(lab)
for i in order:
    s = sl[i]
    print(" comp", int(sz[i]), [(t.start, t.stop) for t in s])
# what's around: in the new labels, which labels neighbour these voxels
dil = ndi.binary_dilation(m, iterations=2) & ~m
print(" neighbours new:", np.bincount(new[dil].ravel(), minlength=8).tolist())
print(" neighbours old:", np.bincount(old[dil].ravel(), minlength=8).tolist())
