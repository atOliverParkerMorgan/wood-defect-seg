"""Round 14: places the round-13 reviewers noted and nobody had fixed, corrected from the CT inside small boxes.
python hand14.py CROPS OUT   (crops: ct, lab, org, pins, sp of one box) -> OUT/<crop>.npz x y z to was (whole-log indices)
d12   DUB_12 cleft: the lobes beside it are Wood (author's pin 9), the cleft is Insect (pins 10 and 11), over its whole length
d40a  DUB_40: one gallery, half Rot -> Insect; the sliver of Knot beside it -> Wood
d40b  DUB_40: galleries under the bark filled to their walls
d40c d10 d8   cracks followed along a corridor given here while the dark line is clear in the CT"""
import sys
from functools import partial
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
S = np.ones((3, 3, 3), bool)
def disk(r):
    a = np.arange(-r, r + 1); return (a[:, None] ** 2 + a[None] ** 2 <= r * r)
def tissue(ct, sig):
    m = (ct > -700) & (ct < 900); return ndi.gaussian_filter(np.where(m, ct, 0), sig) / np.maximum(ndi.gaussian_filter(m.astype(np.float32), sig), .05)
def cavities(ct, r, thr=-600):
    """Air inside the outline: per slice the solid closed with radius r and filled, minus the solid."""
    out = np.zeros(ct.shape, bool); p = r + 2
    for k in range(ct.shape[2]):
        s = np.pad(ct[:, :, k] > thr, p, mode="edge"); out[:, :, k] = (ndi.binary_fill_holes(ndi.binary_closing(s, disk(r))) & ~s)[p:-p, p:-p]
    return out
def line_contrast(ct, sp, angles, length=13, off=4):
    """How much darker a line through the voxel (best of the given directions in the section) is than the tissue at both sides."""
    g = ndi.gaussian_filter1d(np.clip(ct, -900, 400), 1.0 / sp[2], axis=2); best = np.full(ct.shape, -1e3, np.float32)
    for a in angles:
        t = np.arange(-(length // 2), length // 2 + 1); n = length + 2 * off + 2; c = n // 2; K = np.zeros((3, n, n), np.float32)
        for i, o in enumerate((0, -off, off)):
            for q in t: K[i, int(round(c + q * np.cos(a) - o * np.sin(a))), int(round(c + q * np.sin(a) + o * np.cos(a)))] += 1
        r = [ndi.convolve(g, (k / k.sum())[:, :, None]) for k in K]; best = np.maximum(best, np.minimum(r[1], r[2]) - r[0])
    return best
def d12(ct, lab, sp, org):
    new = lab.copy(); X, Y, Z = np.ogrid[tuple(slice(o, o + n) for o, n in zip(org, ct.shape))]; at = lambda x, y, z: (x - org[0], y - org[1], z - org[2])
    box = np.broadcast_to((X >= 255) & (X < 330) & (Y >= 445) & (Z >= 985) & (Z < 1405), lab.shape); t = tissue(ct, (1.6, 1.6, 4))
    q, _ = ndi.label((t > -215) & box & np.isin(lab, (1, 4)), S); m = q == q[at(298, 487, 1248)]; lobe = m & (lab == 4)
    m = m | (lab == 1); m = np.stack([ndi.binary_closing(np.pad(m[:, :, k], 6), disk(4))[6:-6, 6:-6] for k in range(m.shape[2])], 2); new[(m & box & (lab == 4) & (t > -330)) | lobe] = 1
    g = ndi.gaussian_filter(np.clip(ct, -1000, 200), (.7, .7, 3))                       # the slit is one voxel wide at its ends; the stem opens to the outside
    slit = cavities(g, 7, -280) & (Y < 489) & (X >= 264) & (X < 308); stem = cavities(g, 7, -430) & (Y < 502) & (abs(X - 290) <= 8)     # not the gaps under the bark
    cav = (slit | stem) & box & np.isin(lab, (0, 1, 4, 5, 6))
    q, _ = ndi.label(cav, S); k = np.unique(q[at(284, 480, 1200)[0]:at(294, 0, 0)[0], at(0, 480, 0)[1]:at(0, 492, 0)[1], at(0, 0, 1200)[2]:at(0, 0, 1290)[2]]); new[np.isin(q, k[k > 0]) & cav] = 6
    return new
def d40a(ct, lab, sp, org):
    new = lab.copy(); new[lab == 3] = 6; q, n = ndi.label(np.isin(lab, (2, 3)), S)
    k = np.unique(q[lab == 3]); new[(lab == 2) & np.isin(q, k[k > 0])] = 1; return new
def d40b(ct, lab, sp, org):
    new = lab.copy(); g = ndi.gaussian_filter(ct.astype(np.float32), (1, 1, 2)); X, Y, Z = np.ogrid[tuple(slice(o, o + n) for o, n in zip(org, ct.shape))]
    w = (g < -610) & (X >= 188) & (X < 236) & (Y >= 66) & (Y < 96) & (Z >= 516) & (Z < 592); out, _ = ndi.label(ct < -600, S); air = np.bincount(out[lab == 0]).argmax()
    inner = cavities(g, 3, -610); w = w & (inner | (lab == 1)) & np.isin(lab, (0, 1, 4)); w = ndi.binary_opening(w | (lab == 6), np.ones((2, 2, 2))) & np.isin(lab, (0, 1, 4))
    q, _ = ndi.label(w | (lab == 6), S); k = np.unique(q[lab == 6]); new[np.isin(q, k[k > 0]) & w] = 6; return new
# corridors of the cracks in the section: (contrast, half width in voxels, classes it may replace, [(x, y), ...]) in whole-log indices
CRACKS = dict(d8=[(110, 5, (2,), [(230, 228), (265, 206), (300, 195), (335, 188)])],
    d10=[(105, 4, (1, 2), [(418, 286), (435, 288), (460, 293)]), (105, 4, (1, 2), [(403, 306), (430, 311), (454, 318)]), (105, 4, (1, 2), [(396, 322), (420, 332), (444, 341)]),
         (105, 4, (1, 2), [(393, 340), (412, 347), (432, 356)]), (105, 4, (1, 2), [(380, 358), (400, 366), (422, 374)])],
    d40c=[(105, 4, (1, 2), [(383, 332), (400, 340), (416, 349)]), (105, 4, (1, 2), [(370, 347), (390, 365)]), (105, 4, (1, 2), [(420, 318), (436, 321), (453, 327)])])
def crack(name, ct, lab, sp, org):
    new = lab.copy(); X, Y = np.mgrid[org[0]:org[0] + ct.shape[0], org[1]:org[1] + ct.shape[1]]
    for lo, half, into, pts in CRACKS[name]:
        c = line_contrast(ct, sp, np.arctan2(pts[-1][1] - pts[0][1], pts[-1][0] - pts[0][0]) + np.radians((-20, -10, 0, 10, 20)))   # along the corridor: not the rings
        cor = np.zeros(X.shape, bool)
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            dx, dy = x1 - x0, y1 - y0; t = np.clip(((X - x0) * dx + (Y - y0) * dy) / (dx * dx + dy * dy), 0, 1); cor |= np.hypot(X - x0 - t * dx, Y - y0 - t * dy) <= half
        m = cor[:, :, None] & (c > lo) & np.isin(lab, into); q, n = ndi.label(m | (cor[:, :, None] & (lab == 5)), S); z = np.bincount(q.ravel())
        for i, o in enumerate(ndi.find_objects(q), 1):                                        # a crack is a sheet: at least 5 slices and 6 mm across the section
            if z[i] >= 150 and o[2].stop - o[2].start >= 5 and np.hypot(o[0].stop - o[0].start, o[1].stop - o[1].start) * sp[0] >= 6: new[o][(q[o] == i) & m[o]] = 5
    return new
def main(crops, out):
    out.mkdir(parents=True, exist_ok=True)
    for name, f in dict(d12=d12, d40a=d40a, d40b=d40b, **{k: partial(crack, k) for k in CRACKS}).items():
        d = np.load(crops / f"{name}.npz"); ct, lab, org, sp = d["ct"].astype(np.float32), d["lab"], d["org"], d["sp"]; new = f(ct, lab, sp, org)
        new[lab == 7] = 7; P = d["pins"]
        for k in np.unique(P[:, 3]):                                                          # within 2 mm of a pin its own class stays
            p = P[P[:, 3] == k][:, :3] - org; a = np.ones(lab.shape, bool); a[tuple(p.T)] = False; near = ndi.distance_transform_edt(a, sampling=sp) < 2; new[near & (lab == k)] = k
        x, y, z = np.nonzero(new != lab); np.savez_compressed(out / f"{name}.npz", x=(x + org[0]).astype(np.uint16), y=(y + org[1]).astype(np.uint16), z=(z + org[2]).astype(np.uint16), to=new[x, y, z], was=lab[x, y, z])
        np.save(out / f"{name}_new.npy", new); u = {f"{a}>{b}": int(((lab == a) & (new == b)).sum()) for a in range(8) for b in range(8) if a != b and ((lab == a) & (new == b)).any()}
        print(name, u, "cm3", round(len(x) * float(np.prod(sp)) / 1000, 2), flush=True)
if __name__ == "__main__": main(Path(sys.argv[1]), Path(sys.argv[2]))
