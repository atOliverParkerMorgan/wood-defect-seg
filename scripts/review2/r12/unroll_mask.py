"""python unroll_mask.py CASE mask.npy tag : per (z, angle) whether the mask is set at depth 0-35 mm (any value>0), npz"""
import sys, numpy as np
from pathlib import Path
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).parent))
from polar import unwrap, R
case,mp,tag=sys.argv[1],sys.argv[2],sys.argv[3]
ct=np.load(R/"npy"/f"{case}_ct.npy",mmap_mode="r"); lab=np.load(R/"npy"/f"{case}_lab.npy",mmap_mode="r"); M=np.load(mp,mmap_mode="r")
sp=0.756 if case=="DUB_36" else 0.678
d=np.load(R/"img"/f"{case}_unroll.npz"); zs=d["zs"]; out=[]
for z in zs:
    m2=np.asarray(M[:,:,z])
    if not m2.any(): out.append(np.zeros(1440)); continue
    c,l,_=unwrap(np.asarray(ct[:,:,z]),m2,sp)
    out.append((l>0).any(0).astype(float))
np.save(R/"img"/f"{case}_unroll_{tag}.npy",np.array(out)); print("ok")
