"""Cross-sections CT | labels of one log at given slices (cluster): python secs.py CASE z1,z2,.. OUT_DIR"""
import json, os, sys
from pathlib import Path
import nibabel as nib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from view import show
case, zs, out = sys.argv[1], [int(v) for v in sys.argv[2].split(",")], Path(sys.argv[3])
root = Path("data/annotation/cases") / case
meta = json.loads((root / "meta.json").read_text())
L = nib.load(os.environ.get("LABELS", str(root / "final" / f"{case}.nii.gz")))
C = nib.load(meta["ct"])
fig, axs = plt.subplots(len(zs), 2, figsize=(12, 6 * len(zs)))
axs = np.atleast_2d(axs)
for i, z in enumerate(zs):
    l2 = np.asarray(L.dataobj[:, :, z]).astype(np.uint8); c2 = np.asarray(C.dataobj[:, :, z])
    m = np.nonzero((l2 > 0) & (l2 < 7)); x0, x1, y0, y1 = m[0].min(), m[0].max() + 1, m[1].min(), m[1].max() + 1
    show(axs[i, 0], c2[x0:x1, y0:y1], None, f"{case} z{z} CT")
    show(axs[i, 1], c2[x0:x1, y0:y1], l2[x0:x1, y0:y1], f"z{z} labels")
fig.tight_layout(); out.mkdir(parents=True, exist_ok=True); fig.savefig(out / f"{case}_secs_{zs[0]}_{zs[-1]}.png", dpi=60); print("ok")
