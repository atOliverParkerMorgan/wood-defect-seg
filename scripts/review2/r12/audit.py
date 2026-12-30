"""Round 12 audit of one log for the review subagents (2026-12-17, the author: "make sure there are no inconsistencies
in frame intervals ... no bark is over healthy wood ... add missing labels").

steps: per class (knot, rot, bark, crack, insect) the voxels that change between slice z and z+1; a plane where that
       count jumps (>= STEP_MIN voxels and >= STEP_X times the median of the 20 slices around it) is a step: a label
       that starts or stops flat across the log, as a frame interval of a drawing or a slab of a rule leaves it.
       Each step: plane along the log through the changed voxels (CT | labels, z +- 60) and the two cross-sections.
rim:   the outer 35 mm unwrapped (rows depth under the outline, columns angle 0-360) at 8 slices along the log,
       CT | labels: bark lying on wood, galleries without insect.
Writes OUT/CASE/steps.json, steps_*.png, rim_*.png.

python audit.py CASE OUT   (cluster; labels = LABELS or cases/CASE/final/CASE.nii.gz)
"""
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from polar import unwrap  # noqa: E402
from view import rgba  # noqa: E402

STEP_MIN, STEP_X = 150, 4.0
CLS = {2: "knot", 3: "rot", 4: "bark", 5: "crack", 6: "insect"}


def gray(c):
    return np.clip((c.astype(float) + 1000) / 1000, 0, 1)


def main(case, out):
    out = Path(out) / case
    out.mkdir(parents=True, exist_ok=True)
    root = Path("data/annotation/cases") / case
    meta = json.loads((root / "meta.json").read_text())
    lab = np.asarray(nib.load(os.environ.get("LABELS", str(root / "final" / f"{case}.nii.gz"))).dataobj).astype(np.uint8)
    ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
    sp = [float(v) for v in meta["zooms"]]
    nx, ny, nz = lab.shape
    valid = [z for z in range(nz) if (lab[:, :, z] == 7).mean() < 0.2 and ((lab[:, :, z] > 0) & (lab[:, :, z] < 7)).any()]
    z0, z1 = valid[0], valid[-1]
    # steps
    steps = []
    for k, name in CLS.items():
        m = lab == k
        diff = np.array([np.count_nonzero(m[:, :, z] ^ m[:, :, z + 1]) for z in range(nz - 1)], float)
        for z in range(z0 + 1, z1 - 1):
            loc = np.r_[diff[max(z - 10, z0):z], diff[z + 1:min(z + 11, z1)]]
            med = float(np.median(loc)) if len(loc) else 0.0
            if diff[z] >= STEP_MIN and diff[z] >= STEP_X * max(med, 10.0):
                ch = m[:, :, z] ^ m[:, :, z + 1]
                xs, ys = np.nonzero(ch)
                steps.append({"class": name, "z": z, "changed": int(diff[z]), "local_median": med,
                              "gained_at_z+1": int(np.count_nonzero(m[:, :, z + 1] & ~m[:, :, z])),
                              "lost_at_z+1": int(np.count_nonzero(m[:, :, z] & ~m[:, :, z + 1])),
                              "x": [int(xs.min()), int(xs.max())], "y": [int(ys.min()), int(ys.max())],
                              "cx": int(np.median(xs)), "cy": int(np.median(ys))})
        del m
    steps.sort(key=lambda s: -s["changed"])
    (out / "steps.json").write_text(json.dumps({"case": case, "z_valid": [z0, z1], "zooms": sp, "steps": steps}, indent=1))
    for i, s in enumerate(steps[:12]):
        z, cx, cy = s["z"], s["cx"], s["cy"]
        za, zb = max(z - 60, 0), min(z + 61, nz)
        x0, x1 = max(s["x"][0] - 40, 0), min(s["x"][1] + 41, nx)
        y0, y1 = max(s["y"][0] - 40, 0), min(s["y"][1] + 41, ny)
        fig, axs = plt.subplots(3, 2, figsize=(14, 15))
        for r, (c3, l3, n, a0) in enumerate([(ct[cx, y0:y1, za:zb], lab[cx, y0:y1, za:zb], f"x={cx}, rows y {y0}-{y1}", y0),
                                             (ct[x0:x1, cy, za:zb], lab[x0:x1, cy, za:zb], f"y={cy}, rows x {x0}-{x1}", x0)]):
            ext = [za, zb, a0 + c3.shape[0], a0]
            for j in (0, 1):
                axs[r, j].imshow(gray(c3), cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="nearest", extent=ext)
                if j:
                    axs[r, j].imshow(rgba(l3), aspect="auto", interpolation="nearest", extent=ext)
                axs[r, j].axvline(z + 0.5, color="yellow", lw=0.6)
                axs[r, j].set_title(f"{case} plane {n}, cols z {za}-{zb} (stretched); {s['class']} step z{z}/{z + 1}",
                                    fontsize=8)
        for j, zz in enumerate((z, z + 1)):
            axs[2, j].imshow(gray(ct[x0:x1, y0:y1, zz]).T, cmap="gray", vmin=0, vmax=1, interpolation="nearest",
                             extent=[x0, x1, y1, y0])
            axs[2, j].imshow(rgba(lab[x0:x1, y0:y1, zz]).transpose(1, 0, 2), interpolation="nearest",
                             extent=[x0, x1, y1, y0])
            axs[2, j].set_title(f"cross-section z{zz}", fontsize=8)
        for a in axs.ravel():
            a.tick_params(labelsize=6)
        fig.tight_layout()
        fig.savefig(out / f"steps_{i:02d}_{s['class']}_z{z}.png", dpi=55)
        plt.close(fig)
    # rim strips
    zs = [int(v) for v in np.linspace(z0 + 15, z1 - 15, 8)]
    for z in zs:
        c, l, _ = unwrap(ct[:, :, z], lab[:, :, z], sp[0])
        fig, axs = plt.subplots(4, 1, figsize=(24, 9))
        for h in (0, 1):
            sl = slice(h * 720, (h + 1) * 720)
            ext = [h * 180, (h + 1) * 180, c.shape[0] * 0.5 * sp[0], 0]
            for j in (0, 1):
                a = axs[2 * h + j]
                a.imshow(gray(c[:, sl]), cmap="gray", vmin=0, vmax=1, aspect="auto", extent=ext, interpolation="nearest")
                if j:
                    a.imshow(rgba(l[:, sl]), aspect="auto", extent=ext, interpolation="nearest")
                a.set_title(f"{case} z{z} rim, rows depth mm under the outline, cols angle deg"
                            + (" (labels)" if j else " (CT)"), fontsize=8)
                a.tick_params(labelsize=6)
        fig.tight_layout()
        fig.savefig(out / f"rim_z{z}.png", dpi=55)
        plt.close(fig)
    print("ok", case, len(steps), "steps")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
