"""Round 15, laptop: the author's bark line back where rounds 12-14 lost it (points of Bark now in Wood, or of Wood now in Bark; lost15.py), exactly on the drawn slice and
fading over H slices on both sides, so that the line stays the author's and no step along the log comes with it. python taper15.py OUT [CASE ...]"""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from lost_places15 import places
H = 45
def depth(ref, ang, mask, sp):
    """how far (mm) the mask reaches from `ref`, per degree"""
    d = ndi.distance_transform_edt(~ref, sampling=sp); o = np.zeros(360); np.maximum.at(o, ang[mask], d[mask]); return o, d
def taper(lab, old, pts, sp, h=H):
    """lab, old: one crop (x y z), old = the author's time; pts: x y z class. -> new labels"""
    new = lab.copy(); x, y = np.mgrid[:lab.shape[0], :lab.shape[1]]; s = np.isin(lab, (1, 2, 3, 4)).any(2); X, Y = np.nonzero(s)
    for cls in (4, 1):
        oth = 5 - cls
        for z in np.unique(pts[pts[:, 3] == cls][:, 2]):
            q = pts[(pts[:, 3] == cls) & (pts[:, 2] == z)]; D = (old[:, :, z] == cls) & (lab[:, :, z] == oth); g, _ = ndi.label(D, np.ones((3, 3))); near = np.zeros(D.shape, bool); near[q[:, 0], q[:, 1]] = True; near = ndi.binary_dilation(near, np.ones((5, 5), bool)); k = np.unique(g[near & D]); m = np.isin(g, k[k > 0])
            if not m.any(): continue
            sm = lab[:, :, z] > 0; cx, cy = CENTRE if CENTRE else (np.nonzero(sm)[0].mean(), np.nonzero(sm)[1].mean()); ang = (np.degrees(np.arctan2(y - cy, x - cx)) % 360).astype(int); c = np.unique(ang[q[:, 0], q[:, 1]]); ok = np.zeros(360, bool); ok[[(v + i) % 360 for v in c for i in range(-3, 4)]] = True; m &= ok[ang]
            if not m.any(): continue
            ref = lambda l: (l == cls) | (l == 0) if cls == 4 else (l == cls)     # new bark grows inwards from the bark (or the bare surface), new wood outwards from the wood
            d, _ = depth(ref(lab[:, :, z]), ang, m, sp); e = ndi.maximum_filter1d(d, 3, mode="wrap"); e = np.where(ok, np.maximum(d, ndi.gaussian_filter1d(e, 1.5, mode="wrap") * (d > 0)), 0); e = np.maximum(e, ndi.gaussian_filter1d(e, 2, mode="wrap") * .9)
            for j in range(max(z - h, 0), min(z + h + 1, lab.shape[2])):
                l = lab[:, :, j]; w = .5 + .5 * np.cos(np.pi * (j - z) / (h + 1)); 
                if j == z: new[:, :, j][m] = cls; continue
                R = ref(l)
                if not R.any(): continue
                D2 = ndi.distance_transform_edt(~R, sampling=sp); t = (l == oth) & (D2 <= e[ang] * w) & (D2 > 0) & (e[ang] * w > .5 * sp[0]); new[:, :, j][t] = cls
    return new
CENTRE = None
if __name__ == "__main__":
    from spot15 import lab_, edited
    R = Path.home() / "wood-defect-seg/data/annotation/r15"; out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); cs = sys.argv[2:] or [f.stem[:-5] for f in sorted((R / "lost").glob("*_lost.npz"))]
    import json
    for c in cs:
        p = np.load(R / f"lost/{c}_lost.npz")["p"]; p = p[((p[:, 3] == 4) & (p[:, 4] == 1)) | ((p[:, 3] == 1) & (p[:, 4] == 4))]
        G = [q for q in places(p) if len(q) >= 5] if len(p) else []
        if c == "DUB_4": continue    # one loose outline over bark, gap and wood
        if c == "DUB_23": G = [q for q in G if not (q[0, 3] == 1 and q[:, 0].max() > 380 and q[:, 2].min() < 340)]    # restored as a whole by hand15 (the bare face)
        if not G: continue
        p = np.concatenate(G); lo, hi = max(p[:, 2].min() - H, 0), min(p[:, 2].max() + H + 1, lab_(c).shape[2]); E = []; e = np.load(R / f"lost/{c}_old.npz")
        zs = np.unique(p[:, 2]); cut = np.split(zs, np.nonzero(np.diff(zs) > 2 * H + 2)[0] + 1); sp = SP[c][:2] if (SP := json.load(open(R / "spacing.json"))) else None
        for g in cut:
            lo, hi = max(g[0] - H, 0), min(g[-1] + H + 1, lab_(c).shape[2]); b = (slice(0, 512), slice(0, 512), slice(lo, hi)); now = edited(c, b, lab_(c), [R / f"final/all/{c}.npz"]); old = now.copy(); k = (e["z"] >= lo) & (e["z"] < hi); old[e["x"][k], e["y"][k], e["z"][k].astype(int) - lo] = e["to"][k]
            q = p[np.isin(p[:, 2], g)] - [0, 0, lo, 0, 0]; n = taper(now, old, q, sp); i = np.nonzero(n != now); E.append((i[0], i[1], i[2] + lo, n[i], now[i]))
        x, y, z, to, was = (np.concatenate(v) for v in zip(*E)); np.savez_compressed(out / f"{c}_taper.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16), to=to, was=was); print(c, "slices", zs.tolist(), "to bark", int((to == 4).sum()), "to wood", int((to == 1).sum()), flush=True)
