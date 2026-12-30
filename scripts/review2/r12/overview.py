"""Round 12 overview of one log (2026-12-17), the two views that exposed DUB_36's errors, for ranking the other logs by eye.

shell: per 2nd slice and 0.25 deg, the min CT 4-30 mm under the outline (bark left out) -> galleries show as dark streaks;
       panels: CT, CT + insect (magenta) / crack (red), bark depth
core:  planes along the log through each slice's centre (along x and along y), CT and CT + labels

python overview.py CASE OUT_DIR    (cluster; labels = cases/CASE/final/CASE.nii.gz unless LABELS is set)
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


def main(case, out):
    root = Path("data/annotation/cases") / case
    meta = json.loads((root / "meta.json").read_text())
    lab = np.asarray(nib.load(os.environ.get("LABELS", str(root / "final" / f"{case}.nii.gz"))).dataobj).astype(np.uint8)
    ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
    render(case, ct, lab, [float(v) for v in meta["zooms"]], out)


def render(case, ct, lab, sp, out, tag="", shell=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = lab.shape
    zs = list(range(0, nz, 2))
    sh = {k: [] for k in ("ctmin", "ins", "crack", "bark_d")}
    cen = np.full((nz, 2), np.nan)
    for z in range(nz):
        l2 = lab[:, :, z]
        if (l2 == 7).mean() > 0.2 or not ((l2 > 0) & (l2 < 7)).any():
            continue
        m = (l2 > 0) & (l2 < 7)
        cen[z] = ndi.center_of_mass(m)
    for z in (zs if shell else []):
        l2 = lab[:, :, z]
        if np.isnan(cen[z, 0]):
            for k in sh:
                sh[k].append(np.full(1440, np.nan))
            continue
        c, ll, _ = unwrap(ct[:, :, z], l2, sp[0])
        d = np.arange(c.shape[0]) * 0.5 * sp[0]
        sel = (d >= 4) & (d <= 30)
        cc = np.where(ll[sel] == 4, 9999, c[sel])
        sh["ctmin"].append(cc.min(0).astype(np.float32))
        sh["ins"].append((ll[sel] == 6).any(0))
        sh["crack"].append((ll[sel] == 5).any(0))
        bk = ll == 4
        sh["bark_d"].append(np.where(bk.any(0), d[bk.shape[0] - 1 - np.argmax(bk[::-1], 0)], 0))
    if shell:
        _shell(case, sh, zs, nz, out, tag)
    _core(case, ct, lab, sp, cen, out, tag)
    print("ok", case)


def _shell(case, sh, zs, nz, out, tag):
    sh = {k: np.array(v, dtype=np.float32) for k, v in sh.items()}
    np.savez_compressed(out / f"{case}_shell{tag}.npz", zs=np.array(zs), **sh)
    ext = [zs[0], zs[-1], 360, 0]
    fig, axs = plt.subplots(3, 1, figsize=(24, 20))
    g = np.clip((np.where(sh["ctmin"] > 5000, np.nan, sh["ctmin"]) + 950) / 700, 0, 1)
    for i in (0, 1):
        axs[i].imshow(g.T, cmap="gray", aspect="auto", extent=ext, interpolation="nearest")
    ov = np.zeros(g.shape + (4,))
    ov[sh["crack"] > 0] = (1, 0, 0, .6)
    ov[sh["ins"] > 0] = (1, 0, 1, .8)
    axs[1].imshow(ov.transpose(1, 0, 2), aspect="auto", extent=ext, interpolation="nearest")
    axs[2].imshow(sh["bark_d"].T, cmap="viridis", vmin=0, vmax=20, aspect="auto", extent=ext, interpolation="nearest")
    for a, t in zip(axs, ["min CT 4-30 mm under the outline, bark left out (rows angle deg, cols z)",
                          "insect magenta, crack red", "bark depth mm"]):
        a.set_title(f"{case} {t}")
        a.set_xticks(range(0, nz, 50))
    fig.tight_layout()
    fig.savefig(out / f"{case}_shell{tag}.png", dpi=50)
    plt.close(fig)


def _core(case, ct, lab, sp, cen, out, tag):
    nx, ny, nz = lab.shape
    # planes through the centre of each slice
    ok = ~np.isnan(cen[:, 0])
    zz = np.arange(nz)
    cx = np.interp(zz, zz[ok], ndi.median_filter(cen[ok, 0], 25)).round().astype(int)
    cy = np.interp(zz, zz[ok], ndi.median_filter(cen[ok, 1], 25)).round().astype(int)
    px_c = np.stack([ct[:, cy[z], z] for z in zz], 1)
    px_l = np.stack([lab[:, cy[z], z] for z in zz], 1)
    py_c = np.stack([ct[cx[z], :, z] for z in zz], 1)
    py_l = np.stack([lab[cx[z], :, z] for z in zz], 1)
    asp = sp[0] / sp[2]
    rx = np.nonzero(((px_l > 0) & (px_l < 7)).any(1))[0]
    ry = np.nonzero(((py_l > 0) & (py_l < 7)).any(1))[0]
    px_c, px_l = px_c[rx[0]:rx[-1] + 1], px_l[rx[0]:rx[-1] + 1]
    py_c, py_l = py_c[ry[0]:ry[-1] + 1], py_l[ry[0]:ry[-1] + 1]
    hgt = 24 * max(len(rx), len(ry)) * sp[0] / (nz * sp[2])
    fig, axs = plt.subplots(4, 1, figsize=(24, 4 * hgt + 2))
    for i, (c2, l2, n) in enumerate([(px_c, px_l, "x"), (py_c, py_l, "y")]):
        gg = np.clip((c2.astype(float) + 1000) / 1000, 0, 1)
        for j in (0, 1):
            a = axs[2 * i + j]
            a.imshow(gg, cmap="gray", vmin=0, vmax=1, aspect=asp, interpolation="nearest")
            if j:
                o = rgba(l2)
                o[l2 == 1] = (0, 0, 0, 0)
                a.imshow(o, aspect=asp, interpolation="nearest")
            a.set_title(f"{case} plane along the log through each slice's centre, rows {n}, cols z"
                        + (" (labels)" if j else ""), fontsize=9)
            a.set_xticks(range(0, nz, 50))
    fig.tight_layout()
    fig.savefig(out / f"{case}_core{tag}.png", dpi=50)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
