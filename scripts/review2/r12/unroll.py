"""Unrolled shell: for every 2nd slice, polar unwrap; per angle the min CT and the labels over a depth range.
python unroll.py CASE [labels.npy] [tag]  -> npz with ctmin (nz2, NA), depth of min, label maps (any insect / any bark)"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from polar import unwrap, R
case=sys.argv[1]; labp=sys.argv[2] if len(sys.argv)>2 and sys.argv[2]!='-' else R/"npy"/f"{case}_lab.npy"; tag=sys.argv[3] if len(sys.argv)>3 else ""
ct=np.load(R/"npy"/f"{case}_ct.npy",mmap_mode="r"); lab=np.load(labp,mmap_mode="r")
sp=__import__("json").load(open(R/"npy"/f"{case}_meta.json"))["sp"][0] if (R/"npy"/f"{case}_meta.json").exists() else 0.756
vr=None  # not used
zs=list(range(0,lab.shape[2],2))
out={k:[] for k in ("ctmin","dmin","ins","bark_d","crack","wood_dark")}
for z in zs:
    l2=np.asarray(lab[:,:,z])
    if (l2==7).mean()>0.2 or not ((l2>0)&(l2<7)).any():
        for k in out: out[k].append(np.full(1440,np.nan))
        continue
    c,l,_=unwrap(np.asarray(ct[:,:,z]),l2,sp)
    d=np.arange(c.shape[0])*0.5*sp
    sel=(d>=4)&(d<=30)
    cc=c[sel]; ll=l[sel]
    cc2=np.where(ll==4,np.nan,cc) # ignore bark
    out["ctmin"].append(np.nanmin(np.where(np.isnan(cc2),9999,cc2),0))
    out["dmin"].append(d[sel][np.argmin(np.where(np.isnan(cc2),9999,cc2),0)])
    out["ins"].append((ll==6).any(0).astype(float))
    out["crack"].append((ll==5).any(0).astype(float))
    bk=(l==4); out["bark_d"].append(np.array([d[np.nonzero(bk[:,j])[0].max()] if bk[:,j].any() else 0 for j in range(bk.shape[1])]))
    out["wood_dark"].append(np.zeros(1440))
np.savez_compressed(R/"img"/f"{case}_unroll{tag}.npz",zs=np.array(zs),**{k:np.array(v) for k,v in out.items()})
print("ok")
