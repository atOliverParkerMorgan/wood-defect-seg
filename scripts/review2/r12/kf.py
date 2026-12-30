"""Keyframes of the core with a grid: python kf.py CASE z1,z2,.. x0:x1,y0:y1 tag [mask.npy]
CT (grid every 10 px, labels every 20) | labels, envelope outline cyan, crack inside it yellow"""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from scipy import ndimage as ndi
sys.path.insert(0,str(Path(__file__).parent))
from view import rgba, R
case=sys.argv[1]; zs=[int(v) for v in sys.argv[2].split(",")]; (x0,x1),(y0,y1)=[map(int,p.split(":")) for p in sys.argv[3].split(",")]; tag=sys.argv[4]
mp=sys.argv[5] if len(sys.argv)>5 else R/"npy"/f"{case}_core.npy"
ct=np.load(R/"npy"/f"{case}_ct.npy",mmap_mode="r"); lab=np.load(R/"npy"/f"{case}_lab.npy",mmap_mode="r"); E=np.load(mp,mmap_mode="r")
fig,axs=plt.subplots(len(zs),2,figsize=(16,8*len(zs)),squeeze=False)
for i,z in enumerate(zs):
    c=np.asarray(ct[x0:x1,y0:y1,z]).astype(float); l=np.asarray(lab[x0:x1,y0:y1,z]); e=np.asarray(E[x0:x1,y0:y1,z])>0
    g=np.clip((c+1000)/900,0,1).T
    ext=[x0-.5,x1-.5,y1-.5,y0-.5]
    for k in (0,1):
        ax=axs[i,k]; ax.imshow(g,cmap="gray",extent=ext,interpolation="nearest")
        if k:
            ov=rgba(l); ov[e&(l==5)]=(1,1,0,.9); ax.imshow(ov.transpose(1,0,2),extent=ext,interpolation="nearest")
        if e.any(): ax.contour(np.arange(x0,x1),np.arange(y0,y1),e.T.astype(float),[0.5],colors="cyan",linewidths=1)
        ax.set_xticks(range(x0,x1,20)); ax.set_yticks(range(y0,y1,20)); ax.set_xticks(range(x0,x1,10),minor=True); ax.set_yticks(range(y0,y1,10),minor=True)
        ax.grid(which="both",alpha=.35,color="orange",lw=.5); ax.tick_params(labelsize=7); ax.set_title(f"z{z}")
fig.tight_layout(); out=R/"img"/f"{case}_kf_{tag}.png"; fig.savefig(out,dpi=55); print(out)
