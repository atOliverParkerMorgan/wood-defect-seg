"""Round 15: an audit written without the detectors of the earlier rounds. Changes nothing.

SHORT WINDOWS  runs: along every voxel column, a stretch of at most RUN slices whose class differs from the (equal) class on both
               sides while the CT does not change there (smoothed CT in the stretch against its two ends). Clustered in 3-D.
WHOLE LOG      profile: area of each class per slice. polar: bark thickness, and which defect lies where, by angle and slice.
               objects: every knot, rot, crack, insect piece with its CT against the wood shell round it, its extent and its
               direction to the log's axis; the ones that do not look like their class are listed.
MISSED         holes: clear air inside the log labelled wood. dense: tissue labelled wood, as dense as this log's knots.

python audit15.py CASE OUT   (LABELS env) -> OUT/CASE.json, OUT/CASE_polar.npz"""
import json, os, sys, time
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
T0 = time.time()
NAMES = ["bg", "wood", "knot", "rot", "bark", "crack", "insect", "ign"]
RUN, S26 = 12, np.ones((3, 3, 3), bool)
case, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
sx, sz = float(meta["zooms"][0]), float(meta["zooms"][2]); vv = sx * sx * sz
lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
box = ndi.find_objects(((lab > 0) & (lab < 7)).any(2).astype(np.uint8))[0]; ox, oy = box[0].start, box[1].start
lab, ct = np.ascontiguousarray(lab[box]), np.ascontiguousarray(ct[box])
X, Y, Z = lab.shape
ok = np.array([(lab[::3, ::3, z] != 7).all() and (lab[::3, ::3, z] > 0).any() for z in range(Z)]); zv = np.flatnonzero(ok); za, zb = zv[0], zv[-1]
sm = np.empty(ct.shape, np.int16)                                    # CT smoothed in the section only
for z in range(Z):
    sm[:, :, z] = ndi.uniform_filter(ct[:, :, z].astype(np.float32), 3)
wood = lab[:, :, zv[::10]] == 1; w = ct[:, :, zv[::10]][wood]
wm, ws = float(np.median(w)), float(1.4826 * np.median(np.abs(w - np.median(w))))
kn = ct[:, :, zv[::10]][lab[:, :, zv[::10]] == 2]; km = float(np.median(kn)) if kn.size else wm + 200
R = dict(case=case, zooms=[sx, sz], z=[int(za), int(zb)], wood=[round(wm), round(ws)], knot=round(km))

def clusters(mask, minvol, extra=None):
    cl, n = ndi.label(mask, S26); res = []
    if not n:
        return cl, res
    cnt = np.bincount(cl.ravel()); objs = ndi.find_objects(cl)
    for i in np.flatnonzero(cnt[1:] * vv >= minvol) + 1:
        res.append((int(i), objs[i - 1], int(cnt[i])))
    return cl, res
def place(s, q):
    p = np.nonzero(q); return dict(x=int(np.median(p[0])) + s[0].start + ox, y=int(np.median(p[1])) + s[1].start + oy, z=[s[2].start, s[2].stop - 1])

# ---- short windows
flat = lab.reshape(-1, Z); chg = np.flatnonzero(flat[:, 1:] != flat[:, :-1])          # index in the (Z-1)-wide grid
col, pos = np.divmod(chg, Z - 1)
same = col[1:] == col[:-1]; ln = pos[1:] - pos[:-1]
i = np.flatnonzero(same & (ln <= RUN)); c, a, b = col[i], pos[i] + 1, pos[i + 1] + 1      # the stretch is [a, b)
K, J = flat[c, a - 1], flat[c, a]; good = (flat[c, b] == K) & (a > za) & (b < zb) & (K != 7) & (J != 7)
c, a, b, K, J = c[good], a[good], b[good], K[good], J[good]; fs = sm.reshape(-1, Z)
mid = fs[c, (a + b) // 2].astype(int); ends = (fs[c, a - 1].astype(int) + fs[c, b]) // 2; still = np.abs(mid - ends) < 70
R["runs_raw"] = {}; runs = []
for k in range(7):
    for j in range(7):
        q = (K == k) & (J == j)
        if k == j or not q.any():
            continue
        R["runs_raw"][f"{NAMES[k]}|{NAMES[j]}"] = int((b - a)[q].sum())
        q &= still
        if q.sum() * sx * sx < 6:
            continue
        m = np.zeros(lab.shape, bool); mf = m.reshape(-1, Z); cc, aa, bb = c[q], a[q], b[q]
        for t in range(RUN):
            u = aa + t < bb; mf[cc[u], aa[u] + t] = True
        cl, L = clusters(m, 3)
        for n, s, cnt in L:
            o = cl[s] == n; foot = o.any(2); area = np.count_nonzero(foot) * sx * sx
            rad = float(ndi.distance_transform_edt(np.pad(foot, 1)).max()) * sx
            if rad < 1.3 or area < 8:
                continue
            runs.append(dict(around=NAMES[k], inside=NAMES[j], area=round(area, 1), rad=round(rad, 1), mm3=round(cnt * vv, 1), ct=round(float(ct[s][o].mean())), **place(s, o)))
        del m, cl
R["runs"] = sorted(runs, key=lambda r: -r["area"] * r["rad"])[:80]; R["runs_n"] = len(runs)
# ---- profiles and jumps
prof = np.array([np.bincount(lab[:, :, z].ravel(), minlength=8)[:8] for z in range(Z)]) * sx * sx
R["jumps"] = []
for k in (2, 3, 4, 5, 6):
    p = prof[:, k]; d = np.abs(np.diff(p)); loc = ndi.median_filter(d, 41) + .004 * ndi.median_filter(p, 41)[:-1] + 6
    for z in np.argsort(-(d / loc))[:6]:
        if ok[z] and ok[z + 1] and d[z] / loc[z] > 5 and d[z] > 40:
            R["jumps"].append(dict(cls=NAMES[k], z=int(z), mm2=[round(p[z]), round(p[z + 1])], ratio=round(float(d[z] / loc[z]), 1)))
# ---- polar maps
solid = (lab > 0) & (lab < 7); NA = 360
gx, gy = np.mgrid[0:X, 0:Y]; cen = np.array([[gx[solid[:, :, z]].mean(), gy[solid[:, :, z]].mean()] if solid[:, :, z].any() else [np.nan] * 2 for z in range(0, Z)])
for d in (0, 1):
    v = np.isfinite(cen[:, d]); cen[:, d] = np.interp(np.arange(Z), np.flatnonzero(v), cen[v, d]); cen[:, d] = ndi.gaussian_filter1d(cen[:, d], 15, mode="nearest")
rr = np.arange(0, int(np.hypot(X, Y) / 2) + 2, .5); th = np.deg2rad(np.arange(NA)); zz = np.arange(za, zb + 1, 2)
thick, outer = np.zeros((NA, zz.size), np.float32), np.zeros((NA, zz.size), np.float32); has = {k: np.zeros((NA, zz.size), np.float32) for k in (2, 3, 5, 6)}
for n, z in enumerate(zz):
    px = np.clip(np.rint(cen[z, 0] + np.cos(th)[:, None] * rr).astype(int), 0, X - 1); py = np.clip(np.rint(cen[z, 1] + np.sin(th)[:, None] * rr).astype(int), 0, Y - 1)
    P = lab[px, py, z]; P[(np.abs(cen[z, 0] + np.cos(th)[:, None] * rr - px) > 1) | (np.abs(cen[z, 1] + np.sin(th)[:, None] * rr - py) > 1)] = 0
    thick[:, n] = (P == 4).sum(1) * .5 * sx; outer[:, n] = np.where(P > 0, rr, 0).max(1) * sx
    for k in has:
        has[k][:, n] = (P == k).sum(1) * .5 * sx
np.savez_compressed(out / f"{case}_polar.npz", thick=thick, outer=outer, z=zz, prof=prof, cen=cen + [ox, oy], **{NAMES[k]: v for k, v in has.items()})
R["bark"] = dict(median=round(float(np.median(thick)), 2), p10=round(float(np.percentile(thick, 10)), 2), p90=round(float(np.percentile(thick, 90)), 2), bare=round(float((thick < .5).mean()), 3),
                 rough=round(float(np.abs(np.diff(thick, axis=1)).mean()), 3))
# steps of the bark that hold over an arc: mean thickness of an arc of 12 degrees over 12 slices before and after
bl = ndi.uniform_filter(thick, (13, 1), mode=("wrap", "nearest"))
d1 = ndi.uniform_filter1d(bl, 6, axis=1, origin=2, mode="nearest"); d2 = ndi.uniform_filter1d(bl, 6, axis=1, origin=-3, mode="nearest"); st = np.abs(d2 - d1)
R["bark_steps"] = []; s2 = st.copy()
for _ in range(12):
    p, n = np.unravel_index(np.argmax(s2), s2.shape)
    if s2[p, n] < 3:
        break
    R["bark_steps"].append(dict(deg=int(p), z=int(zz[n]), mm=[round(float(d1[p, n]), 1), round(float(d2[p, n]), 1)])); s2[max(p - 15, 0):p + 16, max(n - 15, 0):n + 16] = 0
# ---- objects
ax = cen; odd = []
for k, vmin in ((2, 60), (3, 30), (5, 15), (6, 8)):
    cl, L = clusters(lab == k, vmin); cnts = len(L)
    for n, s, cnt in L:
        e = tuple(slice(max(t.start - 3, 0), t.stop + 3) for t in s); o = cl[e] == n
        sh = ndi.binary_dilation(o, S26, iterations=3) & (lab[e] == 1); v = ct[e][o]; p = np.argwhere(o)
        if len(p) > 40000: p = p[:: len(p) // 40000]
        q = p * [sx, sx, sz]; q = q - q.mean(0); ev, V = np.linalg.eigh(q.T @ q / len(q)); mm = [round(4 * float(np.sqrt(max(t, 0))), 1) for t in ev[::-1]]
        ctr = p.mean(0) + [t.start for t in e]; ra = np.r_[ctr[:2] - ax[int(ctr[2])], 0] * sx; rn = np.linalg.norm(ra); ra = ra / (rn + 1e-6); main = V[:, 2]
        r = dict(cls=NAMES[k], cm3=round(cnt * vv / 1000, 3), mm=mm, ct=round(float(np.median(v))), p10=round(float(np.percentile(v, 10))), shell=round(float(np.median(ct[e][sh]))) if sh.sum() > 20 else None,
                 radial=round(abs(float(main @ ra)), 2), along=round(abs(float(main[2])), 2), r=round(float(rn)), touch=[NAMES[t] for t in np.unique(lab[e][ndi.binary_dilation(o, S26)]) if t not in (0, 1, k)], **place(e, o))
        why = []
        if k == 2 and r["shell"] is not None:
            if r["ct"] < r["shell"] + 15 and "rot" not in r["touch"]: why.append("no denser than the wood round it")
            if mm[0] > 1.8 * mm[1] and r["along"] > .85 and rn > 25: why.append("runs along the log")
            if mm[0] > 1.8 * mm[1] and r["along"] < .5 and r["radial"] < .5 and rn > 25: why.append("runs across the radius")
        if k == 3 and r["shell"] is not None and r["ct"] > r["shell"] + 30 and r["p10"] > wm - 1.5 * ws: why.append("denser than the wood")
        if k == 5:
            if r["p10"] > -350: why.append("no air")
            if mm[0] and (s[2].stop - s[2].start) * sz < 2: why.append("under 2 mm along the log")
        if k == 6 and r["p10"] > -350: why.append("no air")
        if why: odd.append(dict(why="; ".join(why), **r))
    R[f"n_{NAMES[k]}"] = cnts; del cl
R["odd"] = sorted(odd, key=lambda r: -r["cm3"])[:60]; R["odd_n"] = {n: sum(o["cls"] == n for o in odd) for n in ("knot", "rot", "crack", "insect")}
# ---- missed
inner = ndi.distance_transform_edt(np.pad(solid.any(2), 1))[1:-1, 1:-1] > 0
hole = (ct < -650) & (lab == 1); cl, L = clusters(hole, 6); H = []
for n, s, cnt in L:
    e = tuple(slice(max(t.start - 1, 0), t.stop + 1) for t in s); o = cl[e] == n; sh = ndi.binary_dilation(o, S26) & ~o; near = np.bincount(lab[e][sh], minlength=8)
    H.append(dict(mm3=round(cnt * vv, 1), walls=NAMES[int(near.argmax())], bg=round(near[0] / near.sum(), 2), **place(s, cl[s] == n)))
R["holes"] = sorted(H, key=lambda h: -h["mm3"])[:40]; R["holes_n"], R["holes_mm3"] = len(H), round(sum(h["mm3"] for h in H))
thr = wm + .6 * (km - wm); f = np.where(lab == 1, ct, int(wm)).astype(np.float32); f = ndi.gaussian_filter(f, (1.6 / sx, 1.6 / sx, 2 / sz)); den = (f > max(thr, wm + 2.2 * ws)) & (lab == 1); cl, L = clusters(den, 150); D = []
for n, s, cnt in L:
    o = cl[s] == n; p = np.argwhere(o) * [sx, sx, sz]; q = p - p.mean(0); ev = np.linalg.eigvalsh(q.T @ q / len(q))[::-1]
    pl = place(s, o); D.append(dict(cm3=round(cnt * vv / 1000, 2), mm=[round(4 * float(np.sqrt(max(t, 0))), 1) for t in ev], ct=round(float(ct[s][o].mean())), r=round(float(np.hypot(pl["x"] - ox - ax[pl["z"][0], 0], pl["y"] - oy - ax[pl["z"][0], 1])) * sx),
                              knotnear=bool((ndi.binary_dilation(o, S26, iterations=2) & (lab[s] == 2)).any()), **pl))
R["dense"] = sorted(D, key=lambda d: -d["cm3"])[:30]; R["dense_n"] = len(D)
R["sec"] = round(time.time() - T0)
(out / f"{case}.json").write_text(json.dumps(R)); print(case, R["sec"], "s runs", len(runs), "odd", R["odd_n"], "holes", R["holes_n"], "dense", R["dense_n"], "steps", len(R["bark_steps"]))
