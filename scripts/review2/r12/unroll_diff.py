"""python unroll_diff.py CASE tagA tagB : shell min CT, insect in A magenta, added in B (not A) yellow; crack red"""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R=Path(__file__).resolve().parents[1]
case,ta,tb=sys.argv[1:4]
A=np.load(R/"img"/f"{case}_unroll{ta}.npz"); B=np.load(R/"img"/f"{case}_unroll{tb}.npz")
zs=A["zs"]; m=A["ctmin"]; ext=[zs[0],zs[-1],360,0]
n=4; fig,axs=plt.subplots(n,1,figsize=(24,7.5*n))
g=np.clip((m+950)/700,0,1)
q=len(zs)//2
for i,(s0,s1) in enumerate([(0,q),(0,q),(q,len(zs)),(q,len(zs))]):
    e=[zs[s0],zs[s1-1],360,0]
    axs[i].imshow(g[s0:s1].T,cmap="gray",aspect="auto",extent=e,interpolation="nearest")
    if i%2:
        ov=np.zeros(m[s0:s1].shape+(4,)); a=A["ins"][s0:s1]>0; b=B["ins"][s0:s1]>0
        ov[(A["crack"][s0:s1]>0)]=(1,0,0,.5); ov[a]=(1,0,1,.7); ov[b&~a]=(1,1,0,.9)
        axs[i].imshow(ov.transpose(1,0,2),aspect="auto",extent=e,interpolation="nearest")
    axs[i].set_xticks(range(int(zs[s0]),int(zs[s1-1]),25)); axs[i].set_title(f"{case} {'labels: insect magenta, added yellow, crack red' if i%2 else 'min CT 4-30 mm'}")
fig.tight_layout(); fig.savefig(R/"img"/f"{case}_udiff{tb}.png",dpi=50); print("ok")
