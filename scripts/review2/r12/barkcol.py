"""Per slice (step 2) and 1-degree column: median CT of the Bark in the column, its thickness (mm). -> img/CASE_barkcol.npz"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from polar import unwrap, R
case=sys.argv[1]; labp=sys.argv[2] if len(sys.argv)>2 and sys.argv[2]!='-' else R/"npy"/f"{case}_lab.npy"; tag=sys.argv[3] if len(sys.argv)>3 else ""
ct=np.load(R/"npy"/f"{case}_ct.npy",mmap_mode="r"); lab=np.load(labp,mmap_mode="r")
sp=0.756 if case=="DUB_36" else 0.678
zs=list(range(0,lab.shape[2],2)); med=np.full((len(zs),360),np.nan); thk=np.zeros((len(zs),360))
for i,z in enumerate(zs):
    l2=np.asarray(lab[:,:,z])
    if not (l2==4).any(): continue
    c,l,_=unwrap(np.asarray(ct[:,:,z]),l2,sp)
    b=(l==4)
    for a in range(360):
        cb=c[:,a*4:a*4+4][b[:,a*4:a*4+4]]
        if cb.size>8: med[i,a]=np.median(cb); thk[i,a]=cb.size/4*0.5*sp
np.savez_compressed(R/"img"/f"{case}_barkcol{tag}.npz",zs=np.array(zs),med=med,thk=thk); print("ok")
