"""per-piece stats for a pieces npz: python pstats.py CASE pieces.npz out.csv"""
import sys, numpy as np, csv
from pathlib import Path
from scipy import ndimage as ndi
R=Path(__file__).resolve().parents[1]
case,pp,outp=sys.argv[1:4]
ct=np.load(R/"npy"/f"{case}_ct.npy",mmap_mode="r"); lab=np.load(R/"npy"/f"{case}_lab.npy",mmap_mode="r")
sp=np.array([0.756,0.756,0.4]) if case=="DUB_36" else np.array([0.678,0.678,0.4])
d=np.load(pp); xyz=d["xyz"].astype(np.int64); pl=d["lab"]; n=int(d["n"])
# values per voxel
cv=np.empty(len(xyz),np.float32); 
order=np.argsort(xyz[:,2]); 
for z0 in range(0,ct.shape[2],128):
    s=(xyz[:,2]>=z0)&(xyz[:,2]<z0+128)
    if s.any():
        b=np.asarray(ct[:,:,z0:z0+128]); q=xyz[s]; cv[s]=b[q[:,0],q[:,1],q[:,2]-z0]
# neighbours' labels (6-neigh) counts
nb={k:np.zeros(len(xyz),np.int8) for k in (0,4,5,6,3)}
for z0 in range(0,ct.shape[2],128):
    s=np.nonzero((xyz[:,2]>=z0)&(xyz[:,2]<z0+128))[0]
    if not len(s): continue
    lo=max(z0-1,0); b=np.asarray(lab[:,:,lo:z0+129]); q=xyz[s]
    for o in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]:
        qq=q+np.array(o); qq[:,2]-=lo
        okk=(qq[:,2]>=0)&(qq[:,2]<b.shape[2])
        v=np.full(len(qq),1,np.uint8); v[okk]=b[qq[okk,0],qq[okk,1],qq[okk,2]]
        for k in nb: nb[k][s]+=(v==k)
# centre per slice for angle/depth: approx log centre
cen={}
rows=[]
idx=np.argsort(pl); bounds=np.searchsorted(pl[idx],np.arange(n+1))
for i in range(n):
    s=idx[bounds[i]:bounds[i+1]]
    p=xyz[s]; c=cv[s]
    mm=p*sp
    ext=mm.max(0)-mm.min(0)
    if len(p)>3:
        u,sv,vt=np.linalg.svd(mm-mm.mean(0),full_matrices=False); ax=vt[0]; el=sv[0]/max(sv[1],1e-3)
    else: ax=np.array([0,0,1.]); el=1
    rows.append(dict(id=i,n=len(p),cm3=round(len(p)*sp.prod()/1e3,4),x=int(np.median(p[:,0])),y=int(np.median(p[:,1])),z=int(np.median(p[:,2])),
        z0=int(p[:,2].min()),z1=int(p[:,2].max()),ext_x=round(ext[0],1),ext_y=round(ext[1],1),ext_z=round(ext[2],1),
        ctmin=int(c.min()),ctmed=int(np.median(c)),dark850=round(float((c<-850).mean()),2),axz=round(abs(ax[2]),2),elong=round(float(el),1),
        nb_bg=round(float(nb[0][s].sum())/len(s),2),nb_bark=round(float(nb[4][s].sum())/len(s),2),nb_crack=round(float(nb[5][s].sum())/len(s),2),nb_ins=round(float(nb[6][s].sum())/len(s),2),nb_rot=round(float(nb[3][s].sum())/len(s),2)))
with open(outp,"w") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import pandas as pd
