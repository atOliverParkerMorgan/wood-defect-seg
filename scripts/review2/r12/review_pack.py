"""Round 12: images of one log's current state for an image review (laptop). Writes data/annotation/r12/rev2/CASE/.

  polar_<z0>_<z1>.png   the rim unrolled (depth 0-35 mm x angle 0-360 in two halves), CT | labels, at 8 slices
  xs.png                4 whole cross-sections, CT | labels
  stack_<k>.png         for each step of rv/presence steps in STEPS json (optional), the rim at 9 slices around it
  long.png              2 planes along the log off the centre (x = cx + R/2, y = cy - R/2), CT | labels
python review_pack.py CASE [STEPS_JSON]
REV=<dir name under r12> (default rev2); SHIFT=1 moves the 16 rim slices and 4 sections by half a step (new slices),
SHIFT=<fraction> by that fraction of a step (0.25, 0.75: other new slices); SIDE=-1 puts long.png on the opposite side
(x = cx - R/2, y = cy + R/2).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import look  # noqa: E402
import polar as P  # noqa: E402

case = sys.argv[1]
out = look.R12 / os.environ.get("REV", "rev2") / case
out.mkdir(parents=True, exist_ok=True)
ct = look.ct_of(case)
lab = look.lab_of(case)
sp = float(nib.load(str(look.R12 / "after" / f"{case}.nii.gz")).header.get_zooms()[0])
nz = lab.shape[2]
valid = [z for z in range(0, nz, 4) if not (lab[:, :, z] == 7).any() and ((lab[:, :, z] > 0) & (lab[:, :, z] < 7)).sum() > 5000]
z0, z1 = valid[0], valid[-1]


def rim(zs, fname, a_ranges=((0, 180), (180, 360))):
    fig, axs = plt.subplots(2 * len(zs), len(a_ranges), figsize=(13 * len(a_ranges), 1.9 * 2 * len(zs)), squeeze=False)
    for i, z in enumerate(zs):
        pc, pl, _ = P.unwrap(np.asarray(ct[:, :, z]), np.asarray(lab[:, :, z]), sp)
        g = np.clip((pc + 1000) / 1000, 0, 1)
        for j, (a0, a1) in enumerate(a_ranges):
            sel = slice(a0 * P.NA // 360, a1 * P.NA // 360)
            for k in (0, 1):
                ax = axs[2 * i + k, j]
                ax.imshow(g[:, sel], cmap="gray", aspect="auto", interpolation="nearest", extent=[a0, a1, P.D_MM, 0])
                if k:
                    ax.imshow(look.LUT[pl[:, sel]], aspect="auto", interpolation="nearest", extent=[a0, a1, P.D_MM, 0])
                ax.set_xticks(range(a0, a1 + 1, 10)); ax.tick_params(labelsize=6)
                ax.set_ylabel(f"z{z} {'labels' if k else 'CT'}", fontsize=7)
    fig.tight_layout(); fig.savefig(out / fname, dpi=55); plt.close(fig)


# the rim at 16 slices along the log, in two images of 8
SH = os.environ.get("SHIFT", "0")
SH = 0.5 if SH == "1" else float(SH)
zs = np.linspace(z0 + 10, z1 - 10, 16)
zs = list((zs + (zs[1] - zs[0]) * SH).clip(z0, z1).astype(int))
rim(zs[:8], f"polar_a_{zs[0]}_{zs[7]}.png")
rim(zs[8:], f"polar_b_{zs[8]}_{zs[15]}.png")
# 4 whole sections
zx = np.linspace(z0 + 40, z1 - 40, 4)
zx = list((zx + (zx[1] - zx[0]) * SH).clip(z0, z1 - 1).astype(int))
fig, axs = plt.subplots(4, 2, figsize=(14, 28))
for i, z in enumerate(zx):
    l2 = np.asarray(lab[:, :, z]); m = np.nonzero((l2 > 0) & (l2 < 7))
    bx, by = slice(m[0].min(), m[0].max() + 1), slice(m[1].min(), m[1].max() + 1)
    look.show(axs[i, 0], np.asarray(ct[bx, by, z]), None, f"{case} z{z} CT")
    look.show(axs[i, 1], np.asarray(ct[bx, by, z]), l2[bx, by], f"z{z} labels")
fig.tight_layout(); fig.savefig(out / "xs.png", dpi=60); plt.close(fig)
# 2 planes along the log, off the centre (the overview's core planes go through the centre)
zm = (z0 + z1) // 2
l2 = np.asarray(lab[:, :, zm]); m = np.nonzero((l2 > 0) & (l2 < 7))
cx, cy = int(m[0].mean()), int(m[1].mean()); R = (m[0].max() - m[0].min()) / 2
sd = int(os.environ.get("SIDE", "1"))
xp, yp = int(cx + sd * R / 2), int(cy - sd * R / 2)
fig, axs = plt.subplots(4, 1, figsize=(26, 4 * 5.2))
for i, (nm, pos) in enumerate((("x", xp), ("y", yp))):
    c2 = np.asarray(ct[pos, :, z0:z1]) if nm == "x" else np.asarray(ct[:, pos, z0:z1])
    l3 = np.asarray(lab[pos, :, z0:z1]) if nm == "x" else np.asarray(lab[:, pos, z0:z1])
    g = np.clip((c2.astype(float) + 1000) / 1000, 0, 1)
    ext = [z0, z1, g.shape[0], 0]
    axs[2 * i].imshow(g, cmap="gray", aspect="auto", interpolation="nearest", extent=ext)
    axs[2 * i + 1].imshow(g, cmap="gray", aspect="auto", interpolation="nearest", extent=ext)
    axs[2 * i + 1].imshow(look.LUT[l3], aspect="auto", interpolation="nearest", extent=ext)
    axs[2 * i].set_title(f"{case} plane {nm}={pos} along the log (cols z, rows {'y' if nm == 'x' else 'x'}) CT")
    axs[2 * i + 1].set_title(f"{nm}={pos} labels")
    for a in axs[2 * i:2 * i + 2]:
        a.set_xticks(range((z0 // 50) * 50, z1, 50)); a.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(out / "long.png", dpi=55); plt.close(fig)
# presence steps, if given: 9 slices around each step, the angles around it
if len(sys.argv) > 2:
    steps = json.loads(Path(sys.argv[2]).read_text()).get(case, [])
    for k, s in enumerate(steps[:12]):
        a0 = int(max(0, s["a"][0] - 20)); a1 = int(min(360, s["a"][1] + 20))
        zz = [s["z"] + d for d in (-40, -20, -10, -4, 0, 4, 10, 20, 40) if z0 <= s["z"] + d <= z1]
        rim(zz, f"step_{k:02d}_z{s['z']}_a{a0}_{a1}.png", a_ranges=((a0, a1),))
(out / "index.json").write_text(json.dumps(dict(case=case, valid=[z0, z1], polar=[int(v) for v in zs], xs=[int(v) for v in zx])))
print(out)
