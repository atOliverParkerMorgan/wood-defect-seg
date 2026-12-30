"""Views of the bark-depth steps found by bark_steps.py (cluster), one image per step.

Top: the bark depth map around the step (angle x z) with the step's angles boxed.
Rows 2-3: depth x z strips (CT, CT + labels) at three angles inside the step's angular run.
  python bark_blocks.py CASE STEPS_JSON OUT_DIR       (LABELS env overrides the build's labels)
"""
import json, os, sys
from pathlib import Path
import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from polar import unwrap  # noqa: E402
from view import rgba  # noqa: E402

case, sj, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
steps = json.loads(sj.read_text()).get(case, [])
if not steps:
    print("no steps", case); sys.exit()
root = Path("data/annotation/cases") / case
meta = json.loads((root / "meta.json").read_text())
L = nib.load(os.environ.get("LABELS", str(root / "final" / f"{case}.nii.gz")))
C = nib.load(meta["ct"])
sp = [float(v) for v in meta["zooms"]]
lab = np.asarray(L.dataobj).astype(np.uint8)
ct = np.asarray(C.dataobj).astype(np.int16)
nz = lab.shape[2]
out = out / case
out.mkdir(parents=True, exist_ok=True)
cache = {}


def strip(z):
    if z not in cache:
        c, ll, _ = unwrap(ct[:, :, z], lab[:, :, z], sp[0])
        cache[z] = (c, ll)
    return cache[z]


done = set()
for s in steps:
    z = s["z"]
    if any(abs(z - d) < 30 for d in done):
        continue
    done.add(z)
    za, zb = max(z - 100, 0), min(z + 101, nz)
    a0, a1 = s["angles"]
    angs = [a0 + (a1 - a0) * f for f in (0.2, 0.5, 0.8)]
    zz = list(range(za, zb, 2))
    cols_c = {a: [] for a in angs}
    cols_l = {a: [] for a in angs}
    bd = []
    for k in zz:
        c, ll = strip(k)
        d = np.arange(c.shape[0]) * 0.5 * sp[0]
        bk = ll == 4
        bd.append(np.where(bk.any(0), d[bk.shape[0] - 1 - np.argmax(bk[::-1], 0)], 0))
        for a in angs:
            j = int(round(a * 4)) % 1440
            cols_c[a].append(c[:, j]); cols_l[a].append(ll[:, j])
    bd = np.array(bd)
    dmax = 35.0
    fig, axs = plt.subplots(1 + 2 * len(angs), 1, figsize=(16, 4 + 3.2 * 2 * len(angs)))
    w0, w1 = max(a0 - 40, 0), min(a1 + 40, 360)
    axs[0].imshow(bd[:, int(w0 * 4):int(w1 * 4)].T, cmap="viridis", vmin=0, vmax=20, aspect="auto",
                  extent=[za, zb, w1, w0], interpolation="nearest")
    axs[0].add_patch(plt.Rectangle((z - 10, a0), 20, a1 - a0, fill=False, ec="red"))
    for a in angs:
        axs[0].axhline(a, color="white", lw=0.5, ls=":")
    axs[0].set_title(f"{case} bark depth mm (rows angle deg, cols z), step at z{z} angles {a0}-{a1}", fontsize=9)
    for i, a in enumerate(angs):
        cc = np.array(cols_c[a]).T; lc = np.array(cols_l[a]).T
        g = np.clip((cc.astype(float) + 1000) / 1000, 0, 1)
        for j in (0, 1):
            ax = axs[1 + 2 * i + j]
            ax.imshow(g, cmap="gray", vmin=0, vmax=1, aspect="auto", extent=[za, zb, dmax, 0], interpolation="nearest")
            if j:
                ax.imshow(rgba(lc), aspect="auto", extent=[za, zb, dmax, 0], interpolation="nearest")
            ax.axvline(z + 1, color="yellow", lw=0.5)
            ax.set_title(f"angle {a:.1f} deg, rows depth mm under the outline, cols z ({'labels' if j else 'CT'})",
                         fontsize=8)
    for ax in axs:
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out / f"bark_z{z}.png", dpi=60)
    plt.close(fig)
    print("ok", case, z)
