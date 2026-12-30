"""Round 15: single places, by hand, on the laptop. python hand15.py OUT
bridge: the bark ends flat between two sections while the layer goes on in the CT -> its thickness is carried from one section to the other."""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from spot15 import lab_, ct_
def bridge(lab, x0, x1, y0, y1, za, zb):
    """Surface facing low x. Thickness of Bark per y at za and zb, straight in between, laid on the first voxels of tissue."""
    v = np.array(lab[x0:x1, y0:y1, za:zb + 1]); T = lambda a: ndi.gaussian_filter1d(ndi.median_filter((a == 4).sum(0).astype(float), 7, mode="nearest"), 2, mode="nearest"); a, b = T(v[:, :, 0]), T(v[:, :, -1]); new = v.copy()
    for k in range(1, v.shape[2] - 1):
        w = k / (v.shape[2] - 1); t = (1 - w) * a + w * b; s = np.isin(v[:, :, k], (1, 4)); d = np.cumsum(s, 0); m = s & (d <= t[None] + .5) & (v[:, :, k] == 1); new[:, :, k][m] = 4
    return v, new, (x0, y0, za)
def ignore(lab, za, zb):
    """Slices of a misregistered end of the scan -> Ignore, as on DUB_9 and DUB_10 in round 12."""
    v = np.array(lab[:, :, za:zb]); return v, np.full_like(v, 7), (0, 0, za)
def bare(lab, x0, x1, y0, y1, za, zb, case="DUB_13"):
    """Bark drawn on bare wood: growth rings run through it to the surface. Only the solid body of the log, not the flakes in front of it."""
    v = np.array(lab[x0:x1, y0:y1, za:zb]); c = ndi.gaussian_filter(np.array(ct_(case)[x0:x1, y0:y1, za:zb], np.float32), (.8, .8, 2)); r = np.hypot(*np.mgrid[-5:6, -5:6]) <= 5; body = np.stack([ndi.binary_opening(np.pad(c[:, :, k] > -550, 12, mode="edge"), r)[12:-12, 12:-12] for k in range(v.shape[2])], 2)
    q, _ = ndi.label(body); body = q == 1 + np.argmax(np.bincount(q.ravel())[1:]); new = v.copy(); low = np.arange(x0, x1)[:, None, None] >= np.interp(np.arange(za, zb), (270, 290, 315, 330), (x0, 191, 199, 207))[None, None]   # above it the real bark begins
    new[ndi.binary_dilation(body, np.ones((3, 3, 1), bool)) & (v == 4) & low] = 1; return v, new, (x0, y0, za)
def recls(lab, x0, x1, y0, y1, za, zb, was, to):
    v = np.array(lab[x0:x1, y0:y1, za:zb]); return v, np.where(v == was, to, v).astype(np.uint8), (x0, y0, za)
def back(lab, x0, x1, y0, y1, za, zb, case, cls, was):
    """The class of release 2026-12-02 back in a box, where a later round took it away (lost15.py's difference)."""
    e = np.load(Path.home() / f"wood-defect-seg/data/annotation/r15/lost/{case}_old.npz"); v = np.array(lab[x0:x1, y0:y1, za:zb]); new = v.copy(); i = [e[k].astype(int) - o for k, o in zip("xyz", (x0, y0, za))]
    m = np.all([(a >= 0) & (a < n) for a, n in zip(i, v.shape)], 0) & (e["to"] == cls) & (e["was"] == was); j = tuple(a[m] for a in i); t = np.zeros(v.shape, bool); t[j] = True; new[t & (v == was)] = cls; return v, new, (x0, y0, za)
def dark(lab, x0, x1, y0, y1, za, zb, case, cut):
    """Bark on the dry sapwood band that is as dark as the band (bark is bright on the beetle logs): Wood. Bright solid pieces stay."""
    v = np.array(lab[x0:x1, y0:y1, za:zb]); c = np.clip(np.array(ct_(case)[x0:x1, y0:y1, za:zb], np.float32), -1000, 400); w = (v > 0).astype(np.float32); g = (1.2, 1.2, 3); c = ndi.gaussian_filter(c * w, g) / np.maximum(ndi.gaussian_filter(w, g), .05); b = v == 4
    bright = ndi.binary_opening(b & (c > cut), ndi.generate_binary_structure(3, 1)); q, _ = ndi.label(bright); k = np.bincount(q.ravel()); k[0] = 0; keep = ndi.binary_dilation((k > 400)[q], ndi.generate_binary_structure(3, 1), iterations=2) & (c > cut - 40)
    new = v.copy(); new[b & ~keep] = 1; print("greys: band %.0f, bark kept %.0f, bark removed %.0f" % (np.median(c[v == 1]), np.median(c[b & keep]), np.median(c[b & ~keep]))); return v, new, (x0, y0, za)
def close(lab, x0, x1, y0, y1, za, zb, n):
    """Bark missing for at most n slices between Bark on both sides, column by column along the log."""
    v = np.array(lab[x0:x1, y0:y1, za:zb]); b = v == 4; k = np.ones((1, 1, n + 1), bool); c = ndi.binary_closing(np.pad(b, ((0, 0), (0, 0), (n, n))), k)[:, :, n:-n]; c = ndi.binary_opening(c & ~b, np.ones((2, 2, 1), bool)); return v, np.where(c & (v == 1), 4, v).astype(np.uint8), (x0, y0, za)
def face(lab, x0, x1, y0, y1, za, zb, case, thr=-520, r=5):
    """Bark on the wood side of a gap under lifting bark: whatever belongs to the solid body of the log in the section is Wood."""
    v = np.array(lab[x0:x1, y0:y1, za:zb]); c = ndi.gaussian_filter(np.array(ct_(case)[x0:x1, y0:y1, za:zb], np.float32), (.8, .8, 2)); d = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r; new = v.copy()
    for k in range(v.shape[2]):
        q, n = ndi.label(ndi.binary_opening(np.pad(c[:, :, k] > thr, 12, mode="edge"), d)[12:-12, 12:-12])
        if n: body = q == 1 + np.argmax(np.bincount(q.ravel())[1:]); new[:, :, k][ndi.binary_dilation(body, np.ones((3, 3), bool)) & (v[:, :, k] == 4)] = 1
    return v, new, (x0, y0, za)
CUT23 = -455   # valley between the band (-550) and the bark (-380) here
OPS = dict(DUB_23=[(dark, 385, 505, 90, 300, 80, 345, "DUB_23", CUT23), (dark, 370, 455, 90, 250, 340, 388, "DUB_23", CUT23), (back, 370, 505, 90, 335, 85, 359, "DUB_23", 1, 4),   # round 12 laid bark on the bare dry face the author had outlined as Wood on five slices
                   (recls, 330, 385, 150, 205, 1435, 1512, 3, 6)],   # a beetle chamber, the larva is still in it; the author drew it as Insect on z 1466 and 1507
           DUB_13=[(bare, 160, 240, 105, 165, 222, 345)],
           DUB_16=[(dark, 300, 425, 85, 215, 1290, 1466, "DUB_16", -430)],   # a bare dry face, wood rays run through to the surface
           DUB_34=[(close, 80, 155, 340, 420, 1430, 1492, 24)],
           DUB_30=[(face, 165, 264, 58, 118, 1284, 1395, "DUB_30"), (face, 150, 264, 58, 118, 1395, 1408, "DUB_30")],   # rays run through it to the surface, the author's points at z 1365 say Wood
           DUB_21=[(bridge, 0, 48, 236, 292, 201, 238)],   # a bulge at the surface: the bark stopped flat at z 202
           DUB_8=[(ignore, 695, 723)])                       # the log jumps 2-3 voxels at z 695, a knot ends in one slice, the pith moves
if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for c, ops in OPS.items():
        e = []
        for f, *a in ops:
            old, new, o = f(lab_(c), *a); x, y, z = np.nonzero(old != new); e.append((x + o[0], y + o[1], z + o[2], new[x, y, z], old[x, y, z]))
        x, y, z, to, was = (np.concatenate(k) for k in zip(*e)); u = np.unique(np.ravel_multi_index((x, y, z), (512, 512, 4000)), return_index=True)[1]; x, y, z, to, was = (k[u] for k in (x, y, z, to, was)); np.savez_compressed(out / f"{c}_hand.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16), to=to, was=was); print(c, len(x))
