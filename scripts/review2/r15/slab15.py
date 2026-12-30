"""Round 15: a gap in the bark or a block of bark in the wood that lasts a short way along the log. python slab15.py CASE OUT (LABELS env)
Bark is a layer along the log. Where the same place of a section is Bark, then Wood for less than SPAN slices, then Bark again, and the tissue goes on without a
break, the gap is a label error (a patch from an earlier rule or a frame interval), and the same the other way round for Bark. A piece counts when most of it has
the other class at both ends and it is at least 3 voxels thick in the section. Knot of a few slices inside a rot cavity is handled the same way.
A real step in the surface (a chip out of the bark) has background, not Wood, in the gap, so it is not touched. The author's points are kept."""
import json, os, sys, time
from pathlib import Path
import nibabel as nib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path.home() / "r13"))
from scan15 import S26
from fix15 import guard, save
SPAN = 60; OWN = .15; CRUMB = 6000; S6 = ndi.generate_binary_structure(3, 1); S4 = ndi.generate_binary_structure(3, 1)[:, :, 1:2]
def ends(m, lab):
    """For each voxel of m: the class just below and just above its run along z, and the run's length."""
    n = lab.shape[2]; lo = np.full(lab.shape, 7, np.uint8); hi = lo.copy(); a = np.zeros(lab.shape, np.uint16); b = a.copy()
    for z in range(1, n): c = m[:, :, z] & m[:, :, z - 1]; lo[:, :, z] = np.where(c, lo[:, :, z - 1], lab[:, :, z - 1]); a[:, :, z] = np.where(c, a[:, :, z - 1] + 1, 0)
    for z in range(n - 2, -1, -1): c = m[:, :, z] & m[:, :, z + 1]; hi[:, :, z] = np.where(c, hi[:, :, z + 1], lab[:, :, z + 1]); b[:, :, z] = np.where(c, b[:, :, z + 1] + 1, 0)
    return lo, hi, a + b + 1
def like_bark(lab, ct, o, c, g):
    """Does the tissue in a gap look like the bark at its ends and not like the wood further in? Measured 2 voxels away from any air, because the rim of
    every surface is dark. 26 pieces measured by hand: true gaps differ from the wood by 80-210 HU, the two false ones on bare wood by 65."""
    h = 25; r = 14; w = tuple(slice(max(s.start - r, 0), s.stop + r) for s in o[:2]) + (slice(max(o[2].start - h, 0), o[2].stop + h),); v, l = ct[w], lab[w]; m = np.zeros(l.shape, bool)
    a = [g[k].start - w[k].start for k in range(3)]; lo = [max(k, 0) for k in a]; hi = [min(a[k] + c.shape[k], m.shape[k]) for k in range(3)]; m[tuple(slice(p, q) for p, q in zip(lo, hi))] = c[tuple(slice(p - s, q - s) for p, q, s in zip(lo, hi, a))]
    t = ndi.binary_erosion(v > -500, np.ones((5, 5, 1), bool)); f = m.any(2)[:, :, None]; W = ndi.binary_erosion(l == 1, np.ones((7, 7, 1), bool)) & m.any((0, 1))[None, None]; p, e, w = v[m & t], v[(l == 4) & t & f], v[W]
    if len(p) < 30 or len(e) < 30 or len(w) < 30: return False
    p, e, w = float(p.mean()), float(e.mean()), float(w.mean()); return abs(p - w) > 75 and abs(p - e) < abs(p - w) / 2
def slabs(lab, ct, G, sp):
    start, new, rows = lab, lab.copy(), []
    # false blocks go first (twice: one may hide the next), so that the space between two of them is not taken for a gap
    for cls, other, span, least in ((4, 1, SPAN, 150), (4, 1, SPAN, 150), (1, 4, SPAN, 150), (2, 3, 12, 40)):
        lab = new.copy()
        m = lab == cls; lo, hi, L = ends(m, lab); t = m & (L <= span); end = (3, 5, 6) if other == 3 else (other,)
        ok = t & np.isin(lo, end) & np.isin(hi, end)
        if cls == 1: ok &= ct > -550
        if cls == 2: ok &= ct < -450
        core = ndi.binary_opening(ok, S4) if cls == 2 else ndi.binary_opening(ok, np.ones((3, 3, 1), bool)); q, n = ndi.label(core, S26); size = np.bincount(q.ravel())
        for i, o in enumerate(ndi.find_objects(q), 1):
            if size[i] < least: continue
            g = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in o); c = q[g] == i; grow = ndi.binary_dilation(c, S4, iterations=2) & ok[g]
            if G[g][grow].mean() > .02: rows.append([cls, int(size[i])] + [int((s.start + s.stop) / 2) for s in o] + ["pinned"]); continue
            # how much of the voxels of this class around the piece is part of it: a wavy edge of a big region has a lot more of the class right beside it
            near = ndi.binary_dilation(c, np.ones((5, 5, 1), bool)) & ~grow; side = np.bincount(lab[g][near], minlength=8); rows.append([cls, int(grow.sum())] + [int((s.start + s.stop) / 2) for s in o] + [round(float(side[other] / side.sum()), 2), round(float(side[cls] / side.sum()), 2), int(o[2].stop - o[2].start)])
            open_ = cls == 1 and side[0] > .05 * side.sum() and side[1] < .5 * side.sum()   # a slit through the whole layer: air outside, sound wood inside
            if side[cls] > OWN * side.sum() and not open_: rows[-1].append('edge')   # the inner edge of the bark moves: no error by itself
            elif cls == 1 and not like_bark(lab, ct, o, c, g): rows[-1].append('edge')
            else: new[g][grow] = other
    # loose bark that is called Wood: a plate with air or bark around it that hangs on the log by less than 3 voxels
    w = ndi.binary_opening(new == 1, np.ones((3, 3, 1), bool)); q, n = ndi.label(w, S6); size = np.bincount(q.ravel(), minlength=n + 1); size[0] = 0; main_ = int(size.argmax())
    for i, o in enumerate(ndi.find_objects(q), 1):
        if i == main_ or size[i] < 100 or size[i] > 50000: continue
        g = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in o); c = q[g] == i; m = ndi.binary_dilation(c, S4, iterations=2) & (new[g] == 1) & ~ndi.binary_dilation(q[g] == main_, S4); ring = ndi.binary_dilation(m, S6) & ~m; k = np.bincount(new[g][ring], minlength=8) / max(ring.sum(), 1)
        if k[0] + k[4] < .7 or k[0] < .1 or k[1] > .15: continue
        at = np.array([(s.start + s.stop) / 2 for s in o], int).tolist()
        if G[g][m].any(): rows.append([8, int(m.sum())] + at + ["pinned"]); continue
        new[g][m] = 4; rows.append([8, int(m.sum())] + at + [round(float(k[0]), 2), round(float(k[4]), 2), int(o[2].stop - o[2].start)])
    lab = start
    # crumbs: a small piece of Bark that sits in the surface of bare wood. Loose flakes (air around them) and pieces under a seam (gallery or crack beside them) stay.
    q, n = ndi.label(new == 4, S6); size = np.bincount(q.ravel(), minlength=n + 1); pin = np.bincount(q.ravel(), G.ravel(), n + 1)
    for i, o in enumerate(ndi.find_objects(q), 1):
        if size[i] > CRUMB: continue
        g = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in o); m = q[g] == i; k = np.bincount(new[g][ndi.binary_dilation(m, S6) & ~m], minlength=8) / max((ndi.binary_dilation(m, S6) & ~m).sum(), 1)
        if k[1] < .35 or k[3] + k[5] + k[6] > .2 or k[2] + k[4] + k[7] > .1: continue
        c = np.array([(s.start + s.stop) / 2 for s in o], int).tolist()
        if pin[i]: rows.append([9, int(size[i])] + c + ["pinned"]); continue
        t = ct[g] > -650; new[g][m & t] = 1; new[g][m & ~t] = 0; rows.append([9, int(size[i])] + c + [round(float(k[1]), 2), round(float(k[0]), 2), int(o[2].stop - o[2].start)])
    return new, sorted(rows, key=lambda r: -r[1])
if __name__ == "__main__":
    from steps_view import pan
    t0 = time.time(); case, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); [f.unlink() for f in out.glob(f"{case}_*.npz")]
    meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text()); sp = [float(v) for v in meta["zooms"]]
    lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8); ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
    f = Path.home() / f"r13/pins/{case}.npz"; P = np.load(f)["p"].astype(int) if f.exists() else np.zeros((0, 4), int); G = guard(lab, P, sp)
    new, rows = slabs(lab, ct, G, sp); n = save(out / f"{case}_slab.npz", lab, new); mm = float(np.prod(sp)); done = [r for r in rows if r[-1] not in ("pinned", "edge")]; (out / f"{case}.json").write_text(json.dumps(rows))
    print(case, round(n * mm), "mm3", {k: (sum(r[0] == k for r in done), round(sum(r[1] for r in done if r[0] == k) * mm)) for k in (4, 1, 2, 8, 9)}, "pinned or edge", len(rows) - len(done), round(time.time() - t0), "s", flush=True); show = sorted([r for r in done if r[0] in (1, 8)][:7] + [r for r in done if r[0] in (2, 4)][:4]) + [r for r in done if r[0] == 9][:7]
    if show:
        fig, axs = plt.subplots(4, len(show), figsize=(2.6 * len(show), 10.6), squeeze=False)
        for j, r in enumerate(show):
            x, y, z = r[2:5]; h = 32; g = (slice(max(x - h, 0), x + h), slice(max(y - h, 0), y + h)); s = slice(max(z - 50, 0), z + 50); w = (-700, 250)
            pan(axs[0, j], ct[g[0], g[1], z], lab[g[0], g[1], z], w, 1, f"{case} {r[0]} {r[1]}"); pan(axs[1, j], ct[g[0], g[1], z], new[g[0], g[1], z], w, 1, f"{x},{y},{z}"); 
            c = lab.shape[0] / 2; rad = abs(x - c) > abs(y - c); q = (g[0], y, s) if rad else (x, g[1], s); pan(axs[2, j], ct[q], None, w, "auto", "along z"); pan(axs[3, j], ct[q], lab[q], w, "auto", str(r[5:]))
        fig.tight_layout(); fig.savefig(out / f"{case}.png", dpi=50)
