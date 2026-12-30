"""Round 15: every author's point that release 2026-12-02 held and the present state does not, grouped into places, and the difference between the two label sets.
LABELS=<state file> python lost15.py CASE OUT   -> <case>_old.npz (x y z to=class on 2026-12-02 was=class now) and <case>_lost.npz (points: x y z class now)"""
import os, sys, json
from pathlib import Path
import numpy as np, nibabel as nib
sys.path.insert(0, str(Path.home() / "r14"))
from pins_held import lost
c, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); rd = lambda f: nib.load(str(f))
im = rd(os.environ["LABELS"]); b = np.asarray(im.dataobj).astype(np.uint8); a = np.asarray(rd(Path.home() / f"wood-defect-seg/data/release/final_labels_2026-12-02/logs/{c}.nii.gz").dataobj).astype(np.uint8)
x, y, z = np.nonzero(a != b); np.savez_compressed(out / f"{c}_old.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16), to=a[x, y, z], was=b[x, y, z])
f = Path.home() / f"r13/pins/{c}.npz"; P = np.unique(np.load(f)["p"], axis=0) if f.exists() else np.zeros((0, 4), int)
L = lost(a, b, im.header.get_zooms()[:3], P)[0] if len(P) else np.zeros(0, bool); q = P[L].astype(int)
np.savez_compressed(out / f"{c}_lost.npz", p=np.c_[q, b[q[:, 0], q[:, 1], q[:, 2]]] if len(q) else np.zeros((0, 5), int)); print("OK", c, len(x), len(q), flush=True)
