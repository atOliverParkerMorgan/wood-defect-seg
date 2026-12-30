"""Round 12 (2026-12-17): where the wood starts under the bark, from the rays, against the bark's inner edge (cluster).

Oak rays are bright radial lines in the wood that run straight to the cambium; the bark (phloem with dilated, wavy
rays, layered, crevices on top) does not carry them on straight. Per slice (every STEP-th) the rim is unwrapped (rows
depth 0-35 mm under the outline, columns 0.25 deg); the rays are the high-pass of the CT along the angle. At each depth
the continuity of the rays is the correlation (over a +-3 deg window) of the high-pass at that depth with the
high-pass 3 mm deeper. The wood starts at the shallowest depth from which the continuity stays above TAU over the next
4 mm. Writes OUT/CASE_rays.npz (z, wood_start, bark_inner per angle) and OUT/CASE_rays.png (strips with both lines).
python rays.py CASE OUT_DIR       (LABELS env overrides the build's labels)
"""
import json, os, sys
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

STEP, TAU, SHIFT_MM, WIN = 10, 0.45, 3.0, 13
case, out = sys.argv[1], Path(sys.argv[2])
root = Path("data/annotation/cases") / case
meta = json.loads((root / "meta.json").read_text())
sp = [float(v) for v in meta["zooms"]]
L = nib.load(os.environ.get("LABELS", str(root / "final" / f"{case}.nii.gz")))
lab = np.asarray(L.dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
nz = lab.shape[2]
zs = [z for z in range(0, nz, STEP) if (lab[:, :, z] == 7).mean() < 0.2 and ((lab[:, :, z] > 0) & (lab[:, :, z] < 7)).sum() > 5000]


def local_corr(a, b, w):
    am = ndi.uniform_filter1d(a, w, axis=-1, mode="wrap"); bm = ndi.uniform_filter1d(b, w, axis=-1, mode="wrap")
    cov = ndi.uniform_filter1d(a * b, w, axis=-1, mode="wrap") - am * bm
    va = ndi.uniform_filter1d(a * a, w, axis=-1, mode="wrap") - am ** 2
    vb = ndi.uniform_filter1d(b * b, w, axis=-1, mode="wrap") - bm ** 2
    return cov / np.sqrt(np.maximum(va * vb, 1e-6))


W_, B_, Z_ = [], [], []
show = {}
sel = {zs[int(len(zs) * f)] for f in (0.2, 0.4, 0.6, 0.8)}
for z in zs:
    c, ll, _ = unwrap(ct[:, :, z], lab[:, :, z], sp[0])
    dep = np.arange(c.shape[0]) * 0.5 * sp[0]
    c = ndi.gaussian_filter1d(c.astype(np.float32), 1.0, axis=0)      # a little along depth
    hp = c - ndi.gaussian_filter1d(c, 6, axis=1, mode="wrap")
    k = int(round(SHIFT_MM / (0.5 * sp[0])))
    cont = np.full(c.shape, np.nan, np.float32)
    cont[:-k] = local_corr(hp[:-k], hp[k:], WIN)
    n4 = int(round(4.0 / (0.5 * sp[0])))
    ok = ndi.uniform_filter1d(np.nan_to_num(cont, nan=0), n4, axis=0, origin=-(n4 // 2)) > TAU
    ok[dep > 30] = False
    ws = np.where(ok.any(0), dep[np.argmax(ok, 0)], np.nan)
    ws = ndi.median_filter(np.nan_to_num(ws, nan=35), 13, mode="wrap")
    bk = ll == 4
    bi = np.where(bk.any(0), dep[bk.shape[0] - 1 - np.argmax(bk[::-1], 0)] + 0.5 * sp[0], 0)
    W_.append(ws); B_.append(bi); Z_.append(z)
    if z in sel:
        show[z] = (c, ll, ws, bi, cont)
W_, B_ = np.array(W_), np.array(B_)
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / f"{case}_rays.npz", z=np.array(Z_), wood_start=W_.astype(np.float32), bark_inner=B_.astype(np.float32))
has = B_ > 0
over = np.where(has, B_ - W_, np.nan)
st = dict(case=case, bark_cols=int(has.sum()), median_over_mm=round(float(np.nanmedian(over)), 2),
          p75_over=round(float(np.nanpercentile(over, 75)), 2), share_over_2mm=round(float(np.nanmean(over > 2)), 3),
          share_over_4mm=round(float(np.nanmean(over > 4)), 3),
          wood_start_median_bare=round(float(np.nanmedian(np.where(~has, W_, np.nan))), 2))
(out / f"{case}_rays.json").write_text(json.dumps(st))
print(st)
fig, axs = plt.subplots(len(show) * 3, 1, figsize=(26, 4.2 * 3 * len(show)))
for i, (z, (c, ll, ws, bi, cont)) in enumerate(sorted(show.items())):
    ext = [0, 360, 35, 0]
    g = np.clip((c + 900) / 850, 0, 1)
    a0, a1, a2 = axs[3 * i], axs[3 * i + 1], axs[3 * i + 2]
    a0.imshow(g, cmap="gray", aspect="auto", extent=ext, interpolation="nearest")
    a1.imshow(g, cmap="gray", aspect="auto", extent=ext, interpolation="nearest")
    a1.imshow(rgba(ll), aspect="auto", extent=ext, interpolation="nearest")
    a2.imshow(cont, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto", extent=ext, interpolation="nearest")
    ang = np.arange(len(ws)) / 4
    for a in (a0, a1, a2):
        a.plot(ang, ws, color="yellow", lw=0.8)
        a.plot(ang, np.where(bi > 0, bi, np.nan), color="red", lw=0.8)
        a.set_xticks(range(0, 361, 10)); a.tick_params(labelsize=7)
    a0.set_title(f"{case} z{z} rim CT; yellow = wood starts (rays), red = bark inner edge (labels)", fontsize=9)
    a1.set_title("labels", fontsize=8); a2.set_title(f"ray continuity (corr with {SHIFT_MM} mm deeper)", fontsize=8)
fig.tight_layout(); fig.savefig(out / f"{case}_rays.png", dpi=45); plt.close(fig)
