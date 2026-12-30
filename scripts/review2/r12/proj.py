import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R=Path(__file__).resolve().parents[1]
case=sys.argv[1]; src=sys.argv[2] if len(sys.argv)>2 else f"{R}/npy/{case}_lab.npy"; tag=sys.argv[3] if len(sys.argv)>3 else ""
lab=np.load(src,mmap_mode="r")
nx,ny,nz=lab.shape
P={k:[np.zeros((nx,nz)),np.zeros((ny,nz))] for k in (2,3,5,6)}
for z0 in range(0,nz,64):
    b=np.asarray(lab[:,:,z0:z0+64])
    for k in P:
        m=b==k; P[k][0][:,z0:z0+64]=m.sum(1); P[k][1][:,z0:z0+64]=m.sum(0)
fig,axs=plt.subplots(2,1,figsize=(22,10))
for i,ax in enumerate(axs):
    img=np.ones(P[3][i].shape+(3,))
    for k,c in [(2,(1,.6,0)),(3,(0,.6,0)),(5,(1,0,0)),(6,(1,0,1))]:
        a=np.clip(P[k][i]/4,0,1)[...,None]; img=img*(1-a)+np.array(c)*a
    ax.imshow(img,aspect=0.756/0.4*0+0.4/0.756*0+1.89,interpolation="nearest"); ax.set_title(f"{case} projection along {'y' if i==0 else 'x'} (rows {'x' if i==0 else 'y'}, cols z) knot orange rot green crack red insect magenta")
    ax.set_xticks(range(0,nz,100))
fig.tight_layout(); out=R/"img"/f"{case}_proj{tag}.png"; fig.savefig(out,dpi=55); print(out)
