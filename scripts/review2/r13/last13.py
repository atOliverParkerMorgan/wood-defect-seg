"""Round 13, last corrections after looking at the assembled labels. python last13.py CASE PINS_DIR OUT   (LABELS, FACES env)
hand     single places decided in the images (HAND below)
gallery  on the beetle logs a Crack piece that spans <= 8 mm along the log, holds clear air, lies in sound wood and is not part of a
         longer crack is a gallery across the grain (round 12's rule: a few mm along the log = Insect, centimetres = Crack)
ramp     where the bark's inner edge still jumps > 1.2 mm between two slices at a flat face the audit lists, it is smoothed along the log (sigma 7 slices)
         around the jump; never below 1.5 mm of bark
Voxels within 2 mm of a pin of the author that asks for the class they have stay. Writes OUT/CASE.npz + OUT/CASE.json."""
import json, os, sys, time
from collections import Counter
from pathlib import Path
import nibabel as nib, numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path.home() / "rv15/r12"))
from polar import unwrap, NA  # noqa: E402
T0 = time.time(); S = np.ones((3, 3, 3), bool); BEETLE = {f"DUB_{k}" for k in (14, 16, 17, 18, 22, 23, 36, 40)}
# hold: Bark that starts at slice z0 where the slice before it is Wood -> Wood;  air: Rot on open air -> Background;  tube: the Rot piece at a point -> Insect
HAND = {"DUB_23": [("hold", (191, 371, 0, 134, 1485, 1560)), ("tube", (394, 412, 420, 380, 520))],
        "DUB_36": [("hold", (213, 393, 380, 500, 1421, 1445)), ("air", (450, 490, 190, 280, 850, 985))]}
case, pd, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text()); sp = [float(v) for v in meta["zooms"]]
lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8); ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
new = lab.copy(); rep = dict(case=case, hand=[], gallery=0, ramps=0)
for op in HAND.get(case, []):
    if op[0] == "tube":
        x, y, z, a, b = op[1]; c, _ = ndi.label(new[:, :, a:b] == 3, S); w = c[x - 6:x + 7, y - 6:y + 7, z - a]; m = c == np.bincount(w[w > 0]).argmax()
        assert m.sum() * np.prod(sp) < 5000, m.sum(); new[:, :, a:b][m] = 6; rep["hand"].append(["tube", int(m.sum())]); continue
    x0, x1, y0, y1, a, b = op[1]; g = (slice(x0, x1), slice(y0, y1), slice(a, min(b, lab.shape[2])))
    if op[0] == "hold":
        m = (new[g] == 4) & (new[x0:x1, y0:y1, a - 1] == 1)[:, :, None]; new[g][m] = 1
    else:
        m = new[g] == 3; new[g][m] = np.where(ct[g][m] < -600, 0, 4)
    rep["hand"].append([op[0], int(m.sum())])
if case in BEETLE:
    cr = new == 5; c, n = ndi.label(cr, S); ob = ndi.find_objects(c); sz = np.bincount(c.ravel()); ln = np.array([0] + [o[2].stop - o[2].start for o in ob]); long_ = ln * sp[2] > 8
    f = pd / f"{case}.npz"; P = np.load(f)["p"] if f.exists() else np.zeros((0, 4), int); P5 = P[P[:, 3] == 5]
    for i in np.nonzero(~long_)[0]:
        if i == 0 or sz[i] * np.prod(sp) < 3: continue
        g = tuple(slice(max(s.start - 5, 0), s.stop + 5) for s in ob[i - 1]); m = c[g] == i; L = new[g]
        if np.percentile(ct[g][m], 10) > -400 or (L[ndi.binary_dilation(m, S, iterations=2)] == 7).any(): continue
        sh = ndi.binary_dilation(m, S, iterations=4) & ~m; q = np.bincount(L[sh], minlength=8)
        if long_[c[g][sh]].any() or q[2] + q[3] > .15 * sh.sum() or q[0] > .25 * sh.sum(): continue
        if len(P5):
            r = P5[:, :3] - [s.start for s in g]; r = r[((r >= 0) & (r < m.shape)).all(1)]
            if len(r) and ndi.binary_dilation(m, S, iterations=3)[tuple(r.T)].any(): continue
        L[m] = 6; rep["gallery"] += 1
    del c, cr
# ---- ramp
valid = [z for z in range(lab.shape[2]) if (lab[::4, ::4, z] != 7).all() and lab[::4, ::4, z].any()]; z0, z1 = valid[0], valid[-1]; n, px = z1 - z0 + 1, sp[0]
RI = np.full((n, NA), np.nan, np.float32); RO = RI.copy(); C = {}
for i in range(n):
    _, l, C[i] = unwrap(ct[:, :, z0 + i], new[:, :, z0 + i], px); RO[i] = C[i][2]; bk = l == 4; last = bk.shape[0] - 1 - np.argmax(bk[::-1], 0)
    RI[i] = np.where(bk.any(0) & (last * .5 * px > .8), RO[i] - last * .5, np.nan)
D = RO - RI; J = np.zeros(RI.shape, bool); J[:-1] = np.abs(np.diff(D, axis=0)) * px > 1.2                     # on the depth: the outline's own steps do not count
J = ndi.binary_opening(J, np.ones((1, 5), bool)); A = np.zeros(J.shape, bool)       # only at the flat bark/wood faces the audit lists (FACES)
for q in json.loads((Path(os.environ["FACES"]) / f"{case}_faces.json").read_text()):
    if q["cls"] == "bark" and q["other"] == "wood" and 0 <= q["z"] - z0 < n:
        i = q["z"] - z0; bx = q["box"]; gx, gy = np.meshgrid(np.arange(bx[0], bx[1] + 1), np.arange(bx[2], bx[3] + 1), indexing="ij")
        j = np.rint((np.degrees(np.arctan2(gy - C[i][1], gx - C[i][0])) % 360) * NA / 360).astype(int) % NA; A[max(i - 1, 0):i + 2, np.unique(j)] = True
J &= A; rep["ramps"] = int(ndi.label(J, np.ones((3, 3)))[1])
w = np.clip(ndi.gaussian_filter1d(ndi.maximum_filter(J, (29, 7)).astype(np.float32), 4, axis=0) * 1.0, 0, 1)
ok = np.isfinite(D); num, den = ndi.gaussian_filter1d(np.where(ok, D, 0), 7, axis=0), ndi.gaussian_filter1d(ok.astype(np.float32), 7, axis=0)
DS = np.where(ok, num / np.maximum(den, 1e-3), np.nan); DT = np.where(ok, (1 - w) * D + w * np.maximum(DS, np.minimum(D, 1.5 / px)), np.nan)
chg = ok & (np.abs(DT - D) * px > .3); X, Y = np.mgrid[0:lab.shape[0], 0:lab.shape[1]]
for i in np.nonzero(chg.any(1))[0]:
    cx, cy = C[i][0], C[i][1]; j = np.rint((np.degrees(np.arctan2(Y - cy, X - cx)) % 360) * NA / 360).astype(int) % NA; r = np.hypot(X - cx, Y - cy)
    s = new[:, :, z0 + i]; h = chg[i][j]; o, t = RI[i][j], (RO[i] - DT[i])[j]
    s[h & (s == 1) & (r >= t) & (r < o + 1.2)] = 4; s[h & (s == 4) & (r < t) & (r >= o - 1.2)] = 1
# ---- the author's pins win
f = pd / f"{case}.npz"; P = np.load(f)["p"] if f.exists() else np.zeros((0, 4), int); x, y, z = np.nonzero(new != lab); kept = 0
if len(P) and len(x):
    from scipy.spatial import cKDTree
    hand = np.zeros(len(x), bool)
    for k in range(7):
        a, p = lab[x, y, z] == k, P[P[:, 3] == k][:, :3]
        if a.any() and len(p):
            i = np.nonzero(a)[0]; d = cKDTree(p * sp).query(np.column_stack([x, y, z])[i] * sp, distance_upper_bound=2.0)[0]; hand[i[d < 2.0]] = True
    kept = int(hand.sum()); new[x[hand], y[hand], z[hand]] = lab[x[hand], y[hand], z[hand]]; x, y, z = x[~hand], y[~hand], z[~hand]
np.savez_compressed(out / f"{case}.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16), to=new[x, y, z], was=lab[x, y, z])
by = {f"{a}>{b}": k for (a, b), k in Counter(zip(lab[x, y, z].tolist(), new[x, y, z].tolist())).most_common()}
rep.update(voxels=len(x), pins_kept=kept, by=by, s=round(time.time() - T0)); (out / f"{case}.json").write_text(json.dumps(rep)); print(json.dumps(rep), flush=True)
