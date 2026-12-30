"""Round 12 (2026-12-17): where the labels' bark disagrees with the pooled bark presence model (cluster).

The pooled model of round 6 (configs/rulings/presence_pooled.json, the author's drawn columns of six logs, held out
0.84-0.96; not for the stripe logs DUB_2/29/35/39) gives per column (angle, slice) the probability that bark is left
at the surface. Every STEP-th slice (CT averaged over +-3 slices), per column: p, bark at the surface in the labels
(bark within 0-2 mm under the surface), the bark's inner edge, and where the grey rises from the bark's level (1-3 mm)
half-way to the wood's (12-20 mm) (`grey_edge`). Writes OUT/CASE_pres.npz and OUT/CASE_pres.png (maps angle x z):
labels' bark depth, p, disagreements (bark where p < 0.2: red; no bark where p > 0.8: blue), bark edge - grey edge.
python presence_check.py CASE OUT_DIR       (LABELS env overrides the build's labels)
"""
import json, os, sys
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wood_seg.annotation.bark import refine as R

STEP = 4
case, out = sys.argv[1], Path(sys.argv[2])
root = Path("data/annotation/cases") / case
meta = json.loads((root / "meta.json").read_text())
sp = [float(v) for v in meta["zooms"]]
lab = np.asarray(nib.load(os.environ.get("LABELS", str(root / "final" / f"{case}.nii.gz"))).dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.float32)
pooled = R.load_pooled()
nz = lab.shape[2]
zs = [z for z in range(3, nz - 3, STEP) if (lab[:, :, z] == 7).mean() < 0.2 and ((lab[:, :, z] > 0) & (lab[:, :, z] < 7)).sum() > 5000]
Pm, Bs, Bd, Ge = [], [], [], []
for z in zs:
    L = lab[:, :, z]
    fr = R.polar_frame((L > 0) & (L < 7), sp[:2])
    c, th, rs = fr
    slab = ct[:, :, z - 3:z + 4].mean(2)
    dep, P = R.unwrap(slab, c, th, rs, sp[:2])
    _, Lp = R.unwrap(L, c, th, rs, sp[:2], order=0)
    Lp = np.rint(Lp).astype(np.uint8)
    mat = (P > -600) & (Lp > 0) & (Lp < 7)
    surf = np.where(mat.any(0), np.argmax(mat, 0), -1)
    p = R.predict_presence(pooled, R.presence_features(P, surf))
    top = R._rows_below((Lp == 4).astype(np.uint8), surf, 0.0, 2.0).mean(0) > 0.5
    bk = Lp == 4
    last = np.where(bk.any(0), bk.shape[0] - 1 - np.argmax(bk[::-1], 0), -1)
    bd = np.where(last >= 0, (last - surf) * R.DR, 0.0)
    sm = ndi.uniform_filter1d(ndi.uniform_filter1d(P, 5, axis=0), 9, axis=1, mode="wrap")
    g_b = R._rows_below(sm, surf, 1.0, 3.0).mean(0); g_w = R._rows_below(sm, surf, 12.0, 20.0).mean(0)
    half = g_b + 0.5 * (g_w - g_b)
    seg = R._rows_below(sm, surf, 1.0, 16.0)
    above = seg >= half[None, :]
    ge = np.where(above.any(0), 1.0 + np.argmax(above, 0) * R.DR, np.nan)
    ge = np.where(g_w - g_b > 60, ge, np.nan)            # only where the wood is clearly brighter than the bark
    Pm.append(p); Bs.append(top); Bd.append(np.where(surf >= 0, bd, np.nan)); Ge.append(ge)
Pm, Bs, Bd, Ge = map(np.array, (Pm, Bs, Bd, Ge))
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / f"{case}_pres.npz", z=np.array(zs), p=Pm.astype(np.float32), bark_top=Bs, bark_depth=Bd.astype(np.float32),
                    grey_edge=Ge.astype(np.float32))
wrong = Bs & (Pm < 0.2); miss = ~Bs & (Pm > 0.8)
ex = np.where(Bs, Bd - Ge, np.nan)
st = dict(case=case, bark_share=round(float(Bs.mean()), 3), bark_where_p_lt_0_2=round(float(wrong.mean()), 4),
          bare_where_p_gt_0_8=round(float(miss.mean()), 4), median_excess_mm=round(float(np.nanmedian(ex)), 2),
          p90_excess_mm=round(float(np.nanpercentile(ex, 90)), 2), share_excess_gt4=round(float(np.nanmean(ex > 4)), 3))
(out / f"{case}_pres.json").write_text(json.dumps(st)); print(st)
fig, axs = plt.subplots(4, 1, figsize=(26, 22))
ext = [zs[0], zs[-1], 360, 0]
axs[0].imshow(Bd.T, cmap="viridis", vmin=0, vmax=20, aspect="auto", extent=ext, interpolation="nearest")
axs[0].set_title(f"{case} labels: bark depth mm (rows angle, cols z)")
axs[1].imshow(Pm.T, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto", extent=ext, interpolation="nearest")
axs[1].set_title("pooled model: probability of bark at the surface (green bark, red bare)")
dis = np.zeros(Pm.shape + (3,)); dis[..., :] = 0.85
dis[Bs] = (0.6, 0.85, 0.85); dis[wrong] = (0.9, 0.1, 0.1); dis[miss] = (0.1, 0.2, 0.9)
axs[2].imshow(dis.transpose(1, 0, 2), aspect="auto", extent=ext, interpolation="nearest")
axs[2].set_title("labels vs model: teal bark agreed, RED bark where the model says bare (p<0.2), BLUE no bark where it says bark (p>0.8)")
axs[3].imshow(ex.T, cmap="RdBu_r", vmin=-8, vmax=8, aspect="auto", extent=ext, interpolation="nearest")
axs[3].set_title("bark inner edge minus grey edge (mm): red = bark reaches deeper than the grey rise to the wood")
for a in axs:
    a.set_xticks(range(0, nz, 50)); a.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(out / f"{case}_pres.png", dpi=45); plt.close(fig)
