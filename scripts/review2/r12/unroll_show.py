import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R=Path(__file__).resolve().parents[1]
case=sys.argv[1]; tag=sys.argv[2] if len(sys.argv)>2 else ""
d=np.load(R/"img"/f"{case}_unroll{tag}.npz")
zs=d["zs"]; m=d["ctmin"]
fig,axs=plt.subplots(3,1,figsize=(24,22))
g=np.clip((m+950)/700,0,1)
axs[0].imshow(g.T,cmap="gray",aspect="auto",extent=[zs[0],zs[-1],360,0],interpolation="nearest"); axs[0].set_title(f"{case} min CT 4-30 mm under the outline, bark excluded (rows angle, cols z)")
axs[1].imshow(g.T,cmap="gray",aspect="auto",extent=[zs[0],zs[-1],360,0],interpolation="nearest")
ov=np.zeros(m.shape+(4,)); ov[d["ins"]>0]=(1,0,1,.8); ov[(d["crack"]>0)&(d["ins"]==0)]=(1,0,0,.6)
axs[1].imshow(ov.transpose(1,0,2),aspect="auto",extent=[zs[0],zs[-1],360,0],interpolation="nearest"); axs[1].set_title("insect magenta, crack red (any in 4-30 mm)")
axs[2].imshow(d["bark_d"].T,cmap="viridis",vmin=0,vmax=20,aspect="auto",extent=[zs[0],zs[-1],360,0],interpolation="nearest"); axs[2].set_title("bark depth mm (0-20)")
for a in axs: a.set_xticks(range(0,int(zs[-1]),50))
fig.tight_layout(); fig.savefig(R/"img"/f"{case}_unroll{tag}.png",dpi=50); print("ok")
