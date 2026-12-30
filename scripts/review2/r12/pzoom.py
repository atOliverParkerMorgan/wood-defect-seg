"""python pzoom.py CASE z a0 a1 [labels.npy] [tag] : polar strip of one slice between angles a0..a1, depth 0-35mm, big"""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from polar import unwrap, R, D_MM
from view import rgba
case=sys.argv[1]; zs=[int(v) for v in sys.argv[2].split(",")]; a0,a1=float(sys.argv[3]),float(sys.argv[4])
labp=sys.argv[5] if len(sys.argv)>5 and sys.argv[5]!='-' else R/"npy"/f"{case}_lab.npy"; tag=sys.argv[6] if len(sys.argv)>6 else ""
ct=np.load(R/"npy"/f"{case}_ct.npy",mmap_mode="r"); lab=np.load(labp,mmap_mode="r")
sp=0.756 if case=="DUB_36" else 0.678
j0,j1=int(a0*4),int(a1*4)
fig,axs=plt.subplots(len(zs),2,figsize=(22,3.2*len(zs)),squeeze=False)
for i,z in enumerate(zs):
    c,l,_=unwrap(np.asarray(ct[:,:,z]),np.asarray(lab[:,:,z]),sp)
    g=np.clip((c[:,j0:j1]+950)/850,0,1)
    for k in (0,1):
        axs[i,k].imshow(g,cmap="gray",aspect="auto",interpolation="nearest",extent=[a0,a1,D_MM,0])
        if k: axs[i,k].imshow(rgba(l[:,j0:j1]),aspect="auto",interpolation="nearest",extent=[a0,a1,D_MM,0])
        axs[i,k].set_title(f"z{z}",fontsize=8)
fig.tight_layout(); out=R/"img"/f"{case}_pz{tag}_{zs[0]}_{int(a0)}.png"; fig.savefig(out,dpi=60); print(out)
