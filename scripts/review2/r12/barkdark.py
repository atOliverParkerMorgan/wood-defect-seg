"""Bark voxels that look like the dark band: smoothed CT < THR, within the lower part of the bark (<= LOW_MM above wood).
python barkdark.py CASE z0 z1 -> npy/CASE_barkdark.npy (uint8 1)"""
import sys, numpy as np
from pathlib import Path
from scipy import ndimage as ndi
R=Path(__file__).resolve().parents[1]
THR=-440.; LOW_MM=6.; AIR_MM=2.5
case,z0,z1=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
ct=np.load(R/"npy"/f"{case}_ct.npy",mmap_mode="r"); lab=np.load(R/"npy"/f"{case}_lab.npy",mmap_mode="r")
sp=.756 if case=="DUB_36" else .678
out=np.lib.format.open_memmap(R/"npy"/f"{case}_barkdark.npy",mode="w+",dtype=np.uint8,shape=lab.shape)
for a in range(z0,z1,64):
    b=min(a+64,z1); lo,hi=max(a-2,0),b+2
    raw=np.asarray(ct[:,:,lo:hi]).astype(np.float32); c=ndi.gaussian_filter(raw,(2.0,2.0,3.0))
    l=np.asarray(lab[:,:,lo:hi])
    m=np.zeros(l.shape,np.uint8)
    for k in range(l.shape[2]):
        bark=l[:,:,k]==4
        if not bark.any(): continue
        dw=ndi.distance_transform_edt(l[:,:,k]!=1)*sp
        da=ndi.distance_transform_edt(raw[:,:,k]>-628)*sp
        m[:,:,k]=bark&(c[:,:,k]<THR)&(dw<=LOW_MM)&(da>AIR_MM)
    out[:,:,a:b]=m[:,:,a-lo:a-lo+(b-a)]
out.flush(); print("done")
