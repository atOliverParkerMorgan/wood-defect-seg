"""Round 12: ambrosia-beetle galleries labelled Crack become Insect (laptop or cluster; reads r12/after).

A gallery is a tube about 2 mm wide lying across the log (radial or tangential, in the transverse plane): in the
cross-section it looks like a thin dark line, the same as a radial check, but along the log it is a round dot.
A check is a plane that runs along the log. So per 3-D crack piece (26-connected) the thickness along z of each
(x, y) column it covers tells them apart: galleries are a few slices thick, checks tens to hundreds.

A crack piece becomes Insect when the median column thickness is <= MED slices (0.4 mm each), its 90th percentile
<= P90, it spans <= DZMAX slices, it is not within END slices of label 7 / the scanned range, and <= 30 % of its
2-voxel shell is Rot (crack in rot is rot by convention). On DUB_21/30 (seam = Crack) pieces within 4 voxels
of bark stay Crack.
The guide's convention (DEFECT_ANNOTATION_GUIDE, crack Q4): thin networks in one cross-section are Insect.

  python pinholes.py stats CASE..      per piece table for crack and insect
  python pinholes.py run CASE..        writes data/annotation/r12/pinholes/<case>.npz (x, y, z, to, was) + .json
"""
import json, os, sys
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi

R12 = Path(os.environ.get("R12", Path.home() / "wood-defect-seg/data/annotation/r12"))
SRC = Path(os.environ.get("SRC", R12 / "after"))
OUT = Path(os.environ.get("OUT", R12 / "pinholes"))
MED, P90, DZMAX, END, MINVOX, MINDZ = 6, 12, 80, 10, 100, 4
S26 = np.ones((3, 3, 3), bool)
CRACK_SEAM = {"DUB_21", "DUB_30"}  # seam = Crack there: pieces within 4 voxels of bark stay Crack


def pieces(lab, k):
    m = lab == k
    cc, n = ndi.label(m, S26)
    return cc, n, ndi.find_objects(cc)


def colstats(cc, i, s):
    p = cc[s] == i
    cnt = p.sum(axis=2)
    v = cnt[cnt > 0]
    return int(p.sum()), float(np.median(v)), float(np.percentile(v, 90)), s[2].stop - s[2].start, \
        max(s[0].stop - s[0].start, s[1].stop - s[1].start)


def valid_range(lab):
    tis = np.isin(lab, [1, 2, 3, 4, 5, 6]).any(axis=(0, 1))
    zz = np.flatnonzero(tis)
    return zz[0], zz[-1]


def main():
    mode, cases = sys.argv[1], sys.argv[2:]
    OUT.mkdir(parents=True, exist_ok=True)
    for c in cases:
        lab = np.asarray(nib.load(str(SRC / f"{c}.nii.gz")).dataobj).astype(np.uint8)
        za, zb = valid_range(lab)
        if mode == "stats":
            for k in (5, 6):
                cc, n, obj = pieces(lab, k)
                rows = np.array([colstats(cc, i + 1, s) for i, s in enumerate(obj)])
                print(c, k, "pieces", n)
                for lo, hi in [(0, 2), (2, 4), (4, 6), (6, 10), (10, 20), (20, 1e9)]:
                    q = (rows[:, 1] > lo) & (rows[:, 1] <= hi)
                    print(f"   med colz ({lo},{hi}]: n={q.sum():4d} vox={int(rows[q, 0].sum()):8d}")
            continue
        cc, n, obj = pieces(lab, 5)
        rot = lab == 3
        xs, ys, zs, info = [], [], [], []
        for i, s in enumerate(obj):
            vox, med, p90, dz, ext = colstats(cc, i + 1, s)
            if med > MED or p90 > P90 or dz > DZMAX or vox < MINVOX or dz < MINDZ:
                continue
            if s[2].start < za + END or s[2].stop > zb - END:
                continue
            g = tuple(slice(max(a.start - 2, 0), a.stop + 2) for a in s)
            p = cc[g] == i + 1
            sh = ndi.binary_dilation(p, S26, iterations=2) & ~p
            fr = float(rot[g][sh].mean())
            if fr > 0.3:
                continue
            if c in CRACK_SEAM and (lab[g][ndi.binary_dilation(p, S26, iterations=4)] == 4).any():
                continue
            w = np.nonzero(p)
            xs.append(w[0] + g[0].start); ys.append(w[1] + g[1].start); zs.append(w[2] + g[2].start)
            info.append(dict(z=[int(s[2].start), int(s[2].stop - 1)], x=[int(s[0].start), int(s[0].stop - 1)],
                             y=[int(s[1].start), int(s[1].stop - 1)], vox=vox, med=med, p90=p90, rot=round(fr, 2)))
        if xs:
            x, y, z = (np.concatenate(a) for a in (xs, ys, zs))
            np.savez_compressed(OUT / f"{c}.npz", x=x, y=y, z=z, to=np.full(len(x), 6, np.uint8),
                                was=np.full(len(x), 5, np.uint8))
        (OUT / f"{c}.json").write_text(json.dumps(info, indent=0))
        print(c, "pieces", len(info), "vox", sum(d["vox"] for d in info), flush=True)


if __name__ == "__main__":
    main()
