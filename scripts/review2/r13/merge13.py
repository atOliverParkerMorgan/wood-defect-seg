"""State + edit files in order -> new state. python merge13.py IN.nii.gz OUT.nii.gz EDIT.npz ... (a voxel changes only while it has its `was`)"""
import sys, os
import nibabel as nib, numpy as np
im = nib.load(sys.argv[1]); a = np.asarray(im.dataobj).astype(np.uint8)
for f in sys.argv[3:]:
    if os.path.exists(f):
        e = np.load(f); i = (e["x"].astype(int), e["y"].astype(int), e["z"].astype(int)); ok = a[i] == e["was"]; a[tuple(v[ok] for v in i)] = e["to"][ok]
        if (~ok).any(): print("stale", f, int((~ok).sum()))
nib.save(nib.Nifti1Image(a, im.affine, im.header), sys.argv[2])
