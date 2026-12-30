"""Round 15: beetle galleries across the grain that are still Crack or Rot become Insect. python gal15.py CASE OUT  (LABELS env)

A gallery is a tube 1-3 mm wide in the section plane: long in the section, a few slices along the log. A check is a plane along
the log. Round 12 (`pinholes.py`) used this per connected piece, so a gallery that touches a check stayed Crack, and half of a
network was Crack and half Insect. Here the thickness along the log is taken per voxel, so a network is cut from the check it touches.
Kept as they are: pieces on the surface or in the bark (checks and furrows), pieces in a knot (its rotten core), tilted sheets
(their extent along the log is more than TILT of their length), and pieces the author clicked as Crack or Rot.
Writes OUT/CASE.npz (x y z to was), OUT/CASE.json and OUT/CASE.png (the largest pieces: CT, before, after)."""
import json, os, sys, time
from pathlib import Path
import nibabel as nib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path.home() / "r13"))
from scan15 import run_length, S26
MAXMM, MINVOX, THICK, TILT, LONG = 4.0, 60, .2, .45, 5.0
def galleries(ct, lab, sp, pins, valid):
    n10 = max(int(round(MAXMM / sp[2])), 4); air = np.isin(lab, (3, 5, 6)); rl = run_length(air); t = np.isin(lab, (3, 5)) & (rl <= n10)
    q, n = ndi.label(t, S26); size = np.bincount(q.ravel()); new = lab.copy(); rows = []
    for i, o in enumerate(ndi.find_objects(q), 1):
        if size[i] < MINVOX: continue
        g = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in o); m = q[g] == i; ext = [(s.stop - s.start) * p for s, p in zip(o, sp)]; L = float(np.hypot(ext[0], ext[1]))
        if L < LONG or ext[2] > max(TILT * L, 3.2): continue
        ring = ndi.binary_dilation(m, S26) & ~m; nb = np.bincount(lab[g][ring], minlength=8) / ring.sum(); thick = float((np.isin(lab[g], (3, 5)) & (rl[g] > n10) & ring).sum() / ring.sum())
        v = np.percentile(ct[g][m], (10, 50)); why = None
        if thick > THICK: why = "part of a check"
        elif nb[4] + nb[0] > .25: why = "surface"
        elif nb[2] > .5: why = "in a knot"
        elif v[0] > -480: why = "not air"
        elif o[2].start - valid[0] < 3 or valid[1] - o[2].stop < 3: why = "scan end"
        p = pins[((pins[:, :3] >= [s.start for s in g]) & (pins[:, :3] < [s.stop for s in g])).all(1)] if len(pins) else pins
        if len(p):
            near = ndi.binary_dilation(m, S26, iterations=2)[tuple((p[:, j] - g[j].start) for j in range(3))]; k = np.bincount(p[near][:, 3], minlength=8)
            if k[5] + k[3] >= 1 and k[5] + k[3] >= k[6]: why = "pinned by the author"
        if why is None: new[g][m] = 6
        rows.append(dict(x=int((o[0].start + o[0].stop) / 2), y=int((o[1].start + o[1].stop) / 2), z=int(np.median(np.nonzero(m)[2])) + g[2].start, vox=int(size[i]), ext=[round(e, 1) for e in ext], thick=round(thick, 2), ct=[int(a) for a in v],
                         rot=int((lab[g][m] == 3).sum()), kept=why, box=[g[0].start, g[0].stop, g[1].start, g[1].stop]))
    # a remainder of Crack closed in by the gallery (two tunnels over each other) goes with it
    q, n = ndi.label(np.isin(new, (3, 5)), S26); size = np.bincount(q.ravel()); left = 0
    for i, o in enumerate(ndi.find_objects(q), 1):
        if size[i] > 400: continue
        g = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in o); m = q[g] == i; ring = ndi.binary_dilation(m, S26) & ~m
        was = ((lab[g] != new[g]) & ring).sum()
        if was and (new[g][ring] == 6).mean() > .4: new[g][m] = 6; left += int(size[i])
    return new, sorted(rows, key=lambda r: -r["vox"]), left
if __name__ == "__main__":
    from steps_view import pan
    t0 = time.time(); case, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text()); sp = [float(v) for v in meta["zooms"]]
    lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8); ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
    ok = [z for z in range(lab.shape[2]) if (lab[::4, ::4, z] != 7).all() and lab[::4, ::4, z].any()]
    f = Path.home() / f"r13/pins/{case}.npz"; P = np.load(f)["p"].astype(int) if f.exists() else np.zeros((0, 4), int)
    new, rows, left = galleries(ct, lab, sp, P, (ok[0], ok[-1])); x, y, z = np.nonzero(new != lab); done = [r for r in rows if r["kept"] is None]
    np.savez_compressed(out / f"{case}.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16), to=new[x, y, z], was=lab[x, y, z])
    mm = float(np.prod(sp)) / 1000; from collections import Counter
    (out / f"{case}.json").write_text(json.dumps(rows)); print(case, len(done), "pieces", len(x), "voxels", round(len(x) * mm, 2), "cm3; remainder", left, "kept", dict(Counter(r["kept"] for r in rows if r["kept"] and r["vox"] >= 200)), round(time.time() - t0), "s", flush=True)
    show = done[:10]
    if show:
        fig, axs = plt.subplots(3, len(show), figsize=(3 * len(show), 9), squeeze=False)
        for a in axs.flat: a.axis("off")
        for j, r in enumerate(show):
            h = max(r["box"][1] - r["box"][0], r["box"][3] - r["box"][2]) // 2 + 14; g = (slice(max(r["x"] - h, 0), r["x"] + h), slice(max(r["y"] - h, 0), r["y"] + h)); c = ct[g[0], g[1], r["z"]]
            pan(axs[0, j], c, None, (-1000, 200), 1, f"{case} z{r['z']} x{r['x']} y{r['y']}"); pan(axs[1, j], c, lab[g[0], g[1], r["z"]], (-1000, 200), 1, "before"); pan(axs[2, j], c, new[g[0], g[1], r["z"]], (-1000, 200), 1, f"after ({r['vox']} vox)")
        fig.tight_layout(); fig.savefig(out / f"{case}.png", dpi=55)
