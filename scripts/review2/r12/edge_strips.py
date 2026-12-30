"""Rim strips (refine's polar frame) with the labels' bark edge (red) and the grey edge (yellow) for checking.
python edge_strips.py CASE z1,z2,z3 OUT_DIR"""
import json, os, sys
from pathlib import Path
import nibabel as nib, numpy as np
from scipy import ndimage as ndi
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from wood_seg.annotation.bark import refine as R
sys.path.insert(0, str(Path(__file__).parent)); from view import rgba
case, zs, out = sys.argv[1], [int(v) for v in sys.argv[2].split(",")], Path(sys.argv[3])
root = Path("data/annotation/cases") / case; meta = json.loads((root / "meta.json").read_text()); sp = [float(v) for v in meta["zooms"]]
L = nib.load(os.environ.get("LABELS", str(root / "final" / f"{case}.nii.gz"))); C = nib.load(meta["ct"])
fig, axs = plt.subplots(len(zs) * 2, 1, figsize=(30, 5 * len(zs)))
for i, z in enumerate(zs):
    lab = np.asarray(L.dataobj[:, :, z]).astype(np.uint8); ct = np.asarray(C.dataobj[:, :, z - 3:z + 4]).astype(np.float32).mean(2)
    c, th, rs = R.polar_frame((lab > 0) & (lab < 7), sp[:2])
    dep, P = R.unwrap(ct, c, th, rs, sp[:2]); _, Lp = R.unwrap(lab, c, th, rs, sp[:2], order=0); Lp = np.rint(Lp).astype(np.uint8)
    mat = (P > -600) & (Lp > 0) & (Lp < 7); surf = np.where(mat.any(0), np.argmax(mat, 0), -1)
    sm = ndi.uniform_filter1d(ndi.uniform_filter1d(P, 5, axis=0), 9, axis=1, mode="wrap")
    g_b = R._rows_below(sm, surf, 1.0, 3.0).mean(0); g_w = R._rows_below(sm, surf, 12.0, 20.0).mean(0)
    seg = R._rows_below(sm, surf, 1.0, 16.0); above = seg >= (g_b + 0.5 * (g_w - g_b))[None, :]
    ge = np.where(above.any(0) & (g_w - g_b > 60), 1.0 + np.argmax(above, 0) * R.DR, np.nan)
    bk = Lp == 4; last = np.where(bk.any(0), bk.shape[0] - 1 - np.argmax(bk[::-1], 0), -1)
    sd = dep[np.maximum(surf, 0)]
    bd = np.where(last >= 0, dep[np.maximum(last, 0)], np.nan); gd = sd + ge
    ang = np.arange(len(th)) * 360 / len(th); ext = [0, 360, dep[-1], dep[0]]
    for k in (0, 1):
        a = axs[2 * i + k]
        a.imshow(np.clip((P + 900) / 850, 0, 1), cmap="gray", aspect="auto", extent=ext, interpolation="nearest")
        if k: a.imshow(rgba(Lp), aspect="auto", extent=ext, interpolation="nearest")
        a.plot(ang, gd, color="yellow", lw=0.7); a.plot(ang, bd, color="red", lw=0.7, ls="--" if k else "-")
        a.set_ylim(22, -3); a.set_xticks(range(0, 361, 10)); a.tick_params(labelsize=7)
        a.set_title(f"{case} z{z} rows mm from the outline, cols angle; yellow = grey edge (halfway bark->wood), red = labels' bark inner edge", fontsize=9)
fig.tight_layout(); out.mkdir(parents=True, exist_ok=True); fig.savefig(out / f"{case}_edges.png", dpi=50); print("ok")
