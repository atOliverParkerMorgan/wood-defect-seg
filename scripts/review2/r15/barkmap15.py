"""Round 15: the bark of a whole log on one picture. python barkmap15.py CASE OUT  (LABELS env)
Unrolled around the log's axis (angle against z): the CT just inside the surface, the same 4 mm deeper, and how thick Bark is on each ray (mm).
A patch, slit or step in the bark that the CT does not show is a label error; straight edges along z or angle are the sign of one."""
import json, os, sys
from pathlib import Path
import nibabel as nib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def maps(lab, ct, sp, n=720, step=2):
    zs = np.arange(0, lab.shape[2], step); T = np.zeros((n, len(zs))); V = np.full((3, n, len(zs)), -1000.); th = np.arange(n) * 2 * np.pi / n; rr = np.arange(0, 330, 1.); C = np.zeros((len(zs), 2)); K = np.full((n, len(zs)), np.nan); last = (256., 256.)
    for j, z in enumerate(zs):
        l = np.asarray(lab[:, :, z]); m = (l > 0) & (l < 7)
        if m.any(): p = np.argwhere(m); last = (p.min(0) + p.max(0)) / 2
        C[j] = last; xi = (last[0] + rr[None] * np.cos(th)[:, None]).round().astype(int); yi = (last[1] + rr[None] * np.sin(th)[:, None]).round().astype(int); ok = (xi >= 0) & (xi < l.shape[0]) & (yi >= 0) & (yi < l.shape[1])
        xi = xi.clip(0, l.shape[0] - 1); yi = yi.clip(0, l.shape[1] - 1); a = l[xi, yi] * ok; u = np.asarray(ct[:, :, z])[xi, yi]; T[:, j] = ((a == 4) & (rr > 0)).sum(1) * sp[0]
        b = (a == 4) & (u > -500); b &= np.roll(b, 2, 1) & np.roll(b, -2, 1); inn = np.where((a == 4).any(1), np.argmax(a == 4, 1), 0); w = (a == 1) & (rr[None] < inn[:, None] - 2) & (rr[None] > inn[:, None] - 14)
        K[:, j] = np.where((b.sum(1) > 0) & (w.sum(1) > 3), (u * b).sum(1) / np.maximum(b.sum(1), 1) - (u * w).sum(1) / np.maximum(w.sum(1), 1), np.nan)
        s = (a > 0) & (a < 7); e = np.where(s.any(1), len(rr) - 1 - s[:, ::-1].argmax(1), 0)
        for d, (p, q) in enumerate(((2, 5), (7, 10), (13, 16))): V[d, :, j] = np.mean([u[np.arange(n), (e - k).clip(0)] for k in range(p, q)], 0) * (e > 0) - 1000 * (e == 0)
    return zs, C, T, V, K
if __name__ == "__main__":
    case, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text()); sp = meta["zooms"]
    lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8); ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16); zs, C, T, V, K = maps(lab, ct, sp); ext = (0, lab.shape[2], 360, 0)
    f, a = plt.subplots(3, 1, figsize=(20, 19))
    for ax, im, t, kw in ((a[0], V[0], "CT 2-4 voxels inside the surface", dict(cmap="gray", vmin=-600, vmax=200)), (a[1], V[2], "CT 13-15 voxels inside", dict(cmap="gray", vmin=-400, vmax=200)), (a[2], T, "Bark on the ray, 0-18 mm", dict(cmap="viridis", vmin=0, vmax=18))):
        ax.imshow(im, aspect="auto", extent=ext, interpolation="nearest", **kw); ax.set_title(f"{case} {t}"); ax.set_yticks(range(0, 361, 20)); ax.set_xticks(range(0, lab.shape[2], 50)); ax.tick_params(labelsize=7)
    f.tight_layout(); f.savefig(out / f"{case}.png", dpi=62); np.savez_compressed(out / f"{case}.npz", C=C, zs=zs, T=T.astype(np.float16), K=K.astype(np.float16)); print(case, "OK", flush=True)
