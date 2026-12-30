"""Voxel mask of the Bark in the flagged blocks (img/CASE_barkblocks.npy on the barkcol grid): -> npy/CASE_barkfix.npy"""
import sys, numpy as np
from pathlib import Path
from scipy import ndimage as ndi
R=Path(__file__).resolve().parents[1]
case=sys.argv[1]
ct=np.load(R/"npy"/f"{case}_ct.npy",mmap_mode="r"); lab=np.load(R/"npy"/f"{case}_lab.npy",mmap_mode="r")
d=np.load(R/"img"/f"{case}_barkcol.npz"); zs=d["zs"]; blk=np.load(R/"img"/f"{case}_barkblocks.npy")
out=np.lib.format.open_memmap(R/"npy"/f"{case}_barkfix.npy",mode="w+",dtype=np.uint8,shape=lab.shape)
n=0
for i,z0 in enumerate(zs):
    if not blk[i].any(): continue
    for z in (z0,z0+1):
        if z>=lab.shape[2]: continue
        c=np.asarray(ct[:,:,z]); l=np.asarray(lab[:,:,z])
        log=ndi.binary_fill_holes(ndi.binary_closing(c>-628,iterations=3)); lb,k=ndi.label(log)
        if k>1: log=lb==(np.argmax(np.bincount(lb.ravel())[1:])+1)
        cx,cy=ndi.center_of_mass(log)
        X,Y=np.nonzero(l==4)
        ang=(np.degrees(np.arctan2(Y-cy,X-cx))%360).astype(int)%360
        sel=blk[i,ang]
        m=np.zeros(l.shape,np.uint8); m[X[sel],Y[sel]]=1
        out[:,:,z]=m; n+=int(sel.sum())
out.flush(); print("voxels",n, "cm3", round(n*0.756*0.756*0.4/1e3,2))
