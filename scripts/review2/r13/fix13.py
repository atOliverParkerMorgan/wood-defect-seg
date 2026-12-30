"""Round 13 fixes for one log, from the CT, at the places faces13.py found. Writes voxels only; nothing is applied.

ignore  DUB_6 z0-38: misregistered first slices (the section shifts at z38, as DUB_9 z0-20 and DUB_10 z0-31) -> Ignore
knot    Knot against Wood ending flat across the log: within +-REACH slices of the face the boundary is solved again by a
        random walker on the smoothed CT, seeded by the label away from the face. A knot that goes on, goes on; one that
        tapers, tapers; no other class is touched. A changed piece is kept only when its CT looks like its new class.
bark    where the bark's inner edge jumps between two slices and one side is a short block or notch (<= SHORT slices, then
        back at the other depth, or the log's end), it takes the depth around it. Between two long stretches the CT of the
        disputed band is compared with the bark outside it and the wood inside it on both sides of the face. The same tissue on both sides: the side labelled otherwise
        takes the other's edge, as far as the block and the tissue go. Different or unclear: left. Bark is never
        stripped to bare wood.
void    one void, one class: a round tunnel followed along the log in the CT with mixed labels becomes Insect (Rot when
        rot or knot surrounds it), only if that leaves fewer class jumps along the log; a sliver (<= CAP slices) of Crack/Insect/Rot capping a larger piece of another takes it.
python fix13.py CASE FACES_DIR OUT   (LABELS env) -> OUT/<step>/CASE.npz (x, y, z, to, was) + OUT/CASE.json
"""
import json, os, sys, time
from collections import Counter
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import random_walker
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path.home() / "rv15/r12"))
from polar import unwrap, NA  # noqa: E402

T0 = time.time()
REACH, _, CAP, KNOT_MM2, GAP, RUN = 36, 14, 8, 60, 40, 80
DRIED = {f"DUB_{k}" for k in (14, 16, 17, 18, 22, 23, 36, 40)}     # dried dark band = wood (release README, conventions)
NOGROW, SHORT = {f"DUB_{k}" for k in (4, 13, 16, 20, 23, 36)}, 60    # viewed: bark is not grown on these logs; slices of a short block
S8, S26 = np.ones((3, 3), bool), np.ones((3, 3, 3), bool)
case, fdir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
sp = np.array([float(v) for v in meta["zooms"]])
lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
F = json.loads((fdir / f"{case}_faces.json").read_text())
nx, ny, nz = lab.shape
valid = np.array([z for z in range(nz) if (lab[::4, ::4, z] != 7).all() and lab[::4, ::4, z].any()])
z0, z1 = int(valid[0]), int(valid[-1])
wood = float(np.median(ct[:, :, z0:z1:16][lab[:, :, z0:z1:16] == 1]))
rep = dict(case=case, wood=wood)


def save(step, new, base):
    x, y, z = np.nonzero(new != base)
    d = out / step; d.mkdir(parents=True, exist_ok=True)
    if len(x):
        np.savez_compressed(d / f"{case}.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16), to=new[x, y, z], was=base[x, y, z])
    rep[step] = dict(voxels=len(x), cm3=round(len(x) * float(sp.prod()) / 1000, 2),
                     by={f"{a}>{b}": n for (a, b), n in Counter(zip(base[x, y, z].tolist(), new[x, y, z].tolist())).most_common(12)})


cur = lab.copy()
if case == "DUB_6":
    new = cur.copy(); new[:, :, :39] = 7; save("ignore", new, cur); cur = new; z0 = 39; F = [f for f in F if f["z"] > 39]

# ---- knot
new = cur.copy(); done = []
for f in [f for f in F if f["cls"] == "knot" and f["other"] == "wood" and f["area"] >= KNOT_MM2]:
    zf = f["z"]; m = int(14 / sp[0])
    sl = (slice(max(f["box"][0] - m, 0), f["box"][1] + m + 1), slice(max(f["box"][2] - m, 0), f["box"][3] + m + 1),
          slice(max(zf - REACH - 14, z0), min(zf + REACH + 15, z1 + 1)))
    L, C = new[sl], ct[sl].astype(np.float32)
    k, w = L == 2, L == 1
    zi = np.arange(sl[2].start, sl[2].stop); near = np.abs(zi - zf - .5) < REACH
    # the faces' own footprint, grown 4 mm: the columns whose label near zf is not trusted
    ka, kb = new[sl[0], sl[1], zf] == 2, new[sl[0], sl[1], zf + 1] == 2
    foot = ndi.distance_transform_edt(~(ka ^ kb)) * sp[0] <= 4.0
    free = foot[:, :, None] & near[None, None, :] & (k | w)
    dk = ndi.distance_transform_edt(k, sampling=sp); dw = ndi.distance_transform_edt(~k, sampling=sp)
    seed = np.zeros(L.shape, np.int8)
    seed[k & ~free & (dk > 1.0)] = 1; seed[w & ~free & (dw > 1.0)] = 2
    sm = ndi.gaussian_filter(np.clip(C, wood - 300, wood + 500), 1.1 / sp)
    h = (slice(None, None, 2),) * 3
    sd, img = seed[h].astype(np.int32), sm[h]
    sd[~(k | w)[h]] = -1                                             # other classes and air: not part of the graph
    if (sd == 1).sum() < 30 or (sd == 2).sum() < 30 or (sd == 0).sum() < 10:
        continue
    s_ = float(img[sd >= 0].std()) + 1e-3
    try:
        P = random_walker(img / s_, sd, beta=90, mode="cg_j", tol=1e-3, spacing=2 * sp, return_full_prob=True)[0]
    except Exception as e:                                           # an isolated unseeded pocket
        done.append(dict(z=zf, error=str(e)[:80])); continue
    P = ndi.zoom(np.nan_to_num(P), [a / b for a, b in zip(L.shape, P.shape)], order=1, grid_mode=True, mode="nearest")[:L.shape[0], :L.shape[1], :L.shape[2]]
    kn = P > .5
    a = free & w & kn; b = free & k & ~kn
    # gate: a changed piece must look like what it becomes, on a scale from the wood (0) to the knot (1) seeds near it
    kept, refused = Counter(), []
    for m_, to in ((a, 2), (b, 1)):
        pc, n_ = ndi.label(m_, S26)
        for i, o in enumerate(ndi.find_objects(pc), 1):
            q = pc[o] == i; nv = int(q.sum())
            g = tuple(slice(max(s_.start - int(10 / v), 0), s_.stop + int(10 / v)) for s_, v in zip(o, sp))
            ks, ws = sm[g][seed[g] == 1], sm[g][seed[g] == 2]
            t = None
            if len(ks) > 200 and len(ws) > 200:
                mk, mw = float(np.median(ks)), float(np.median(ws))
                if mk - mw >= GAP:
                    t = (float(np.median(sm[o][q])) - mw) / (mk - mw)
            if t is not None and (t >= .6 if to == 2 else t <= .4):
                L[o][q] = to; kept[to] += nv
            elif nv >= 200:
                refused.append(dict(to=to, vox=nv, t=None if t is None else round(t, 2)))
    done.append(dict(z=zf, x=f["x"], y=f["y"], mm2=f["area"], to_knot=kept[2], to_wood=kept[1], refused=refused[:6]))
rep["knot_faces"] = done; save("knot", new, cur); cur = new

# ---- bark
new = cur.copy(); bf = [f for f in F if f["cls"] == "bark" and f["other"] == "wood"]; blog = Counter()
if bf:
    Z = np.arange(z0, z1 + 1); need = np.zeros(len(Z), bool); G, PC = {}, {}; px = sp[0]
    for f in bf:
        need[max(f["z"] - z0 - RUN - 12, 0):f["z"] - z0 + RUN + 13] = True
    RI = np.full((len(Z), NA), np.nan, np.float32); RO = RI.copy()         # radius (voxels) of the bark's inner edge and of the outline
    for i in np.nonzero(need)[0]:
        c, l, g = unwrap(ct[:, :, Z[i]], cur[:, :, Z[i]], px); G[i] = g; PC[i] = c.astype(np.int16); RO[i] = g[2]
        bk = l == 4; has = bk.any(0); last = bk.shape[0] - 1 - np.argmax(bk[::-1], 0)
        RI[i] = np.where(has & (last * .5 * px > .8), g[2] - last * .5, np.nan)
    RT = RI.copy(); ang = np.arange(NA) * 360 / NA; rows = np.arange(next(iter(PC.values())).shape[0]) * .5

    def tissue(i, cols, lo, hi):                                      # mean CT of solid tissue between two radii, over 9 slices about i
        v, w = 0.0, 0
        for j in range(max(i - 4, 0), min(i + 5, len(Z))):
            if j in PC:
                r = RO[j, cols][None] - rows[:, None]; m = (r >= lo[None]) & (r <= hi[None]); q = PC[j][:, cols]; m &= (q > -750) & (q < 900)   # neither air nor a foreign body
                v += float(q[m].sum()); w += int(m.sum())
        return v / w if w >= 40 else None
    for f in sorted(bf, key=lambda f: -f["area"]):
        i = f["z"] - z0
        if i not in G or i + 1 not in G:
            continue
        cx, cy = G[i][0], G[i][1]; th = np.degrees(np.arctan2(f["y"] - cy, f["x"] - cx)) % 360
        wd = np.degrees(max(f["box"][1] - f["box"][0], f["box"][3] - f["box"][2]) / max(np.hypot(f["x"] - cx, f["y"] - cy), 1)) / 2 + 3
        up = np.nonzero((np.abs(RT[i + 1] - RT[i]) * px > 1.5) & (np.abs((ang - th + 180) % 360 - 180) <= wd))[0]
        for cols in np.split(up, np.nonzero(np.diff(up) > 4)[0] + 1):
            for cols in np.array_split(cols, max(len(cols) // 28, 1)):
                if len(cols) < 5:
                    continue
                side = {i: RT[i, cols].copy(), i + 1: RT[i + 1, cols].copy()}; m1 = 1 / px
                lo, hi = np.fmin(side[i], side[i + 1]), np.fmax(side[i], side[i + 1])

                def run(j, d, other):                                 # slices until this side is back at the other side's depth (or the log ends)
                    n = 0
                    while 0 <= j < len(Z) and j in G and n < RUN and not np.nanmedian(np.abs(RT[j, cols] - other)) * px < 1.0:
                        j += d; n += 1
                    return n
                na, nb = run(i, -1, side[i + 1]), run(i + 1, 1, side[i])
                if min(na, nb) <= SHORT and max(na, nb) >= 1.5 * min(na, nb):   # a short block or notch between equal depths: it takes the depth around it
                    fix_after, target, length, kind = nb < na, side[i] if nb < na else side[i + 1], min(na, nb), "short"
                else:                                                 # two long stretches: the CT decides
                    bark, wd_ = tissue(i, cols, hi + .7 * m1, RO[i, cols] - .5 * m1), tissue(i, cols, lo - 5 * m1, lo - 1 * m1)
                    if bark is None or wd_ is None:
                        blog["no contrast"] += 1; continue

                    def t(j):                                         # 1 = like the bark, 0 = like the wood, None = cannot say
                        v = tissue(j, cols, lo + .3 * m1, hi - .3 * m1)
                        if v is None:
                            return None
                        if case in DRIED and v < bark - 40:           # the dried dark band under the bright bark is wood on these logs
                            return 0.0
                        return (v - wd_) / (bark - wd_) if abs(bark - wd_) >= 50 else None
                    ta, tb = t(i - 4), t(i + 5)
                    if ta is None or tb is None:
                        blog["no contrast"] += 1; continue
                    if not (1.45 > max(ta, tb) >= min(ta, tb) > .55 or -.6 < min(ta, tb) <= max(ta, tb) < .45):   # beyond both: neither tissue
                        blog["sides differ or unclear"] += 1; continue
                    isb = ta > .55
                    if isb and case in NOGROW:
                        blog["not grown"] += 1; continue
                    target = lo if isb else hi                        # both sides are the same tissue: move the side that says otherwise
                    fix_after, length, kind = (np.nanmean(side[i + 1]) > np.nanmean(side[i])) == isb, RUN, "to bark" if isb else "to wood"
                d = 1 if fix_after else -1; j = i + 1 if fix_after else i; n = bare = 0; path = []; tissue_end = False
                while 0 <= j < len(Z) and j in G and n < length:
                    if np.nanmedian(np.abs(RT[j, cols] - target)) * px < 1.0 or np.isnan(RT[j, cols]).mean() > .5:
                        break                                         # the block has ended
                    if kind != "short" and n % 6 == 0:
                        v = t(j)
                        if v is not None and (v < .5) == (kind == "to bark"):
                            tissue_end = True; break
                    old_t, new_t = (float(np.nanmedian(RO[j, cols] - q_)) * px for q_ in (RT[j, cols], target))
                    bare += new_t < old_t and new_t < max(1.5, .4 * old_t)   # the bark may get thinner, never stripped to the surface
                    path.append(j); j += d; n += 1
                if bare > .1 * max(n, 1):
                    blog["would strip the bark"] += 1; continue
                ramp = min(30, len(path)) if kind != "short" and (n >= RUN or tissue_end) else 0
                for k, q in enumerate(path):
                    w = min(1.0, (len(path) - k) / (ramp + 1)) if ramp else 1.0
                    old = RT[q, cols]; RT[q, cols] = np.where(np.isnan(old), old, w * target + (1 - w) * old)
                blog[kind] += 1
    RT = np.where(np.isnan(RT), np.nan, RT); chg = np.abs(RT - RI) * px > .4
    X, Y = np.mgrid[0:nx, 0:ny]
    for i in np.nonzero(chg.any(1))[0]:
        cx, cy = G[i][0], G[i][1]
        j = np.rint((np.degrees(np.arctan2(Y - cy, X - cx)) % 360) * NA / 360).astype(int) % NA; r = np.hypot(X - cx, Y - cy)
        hit = chg[i][j]; s = new[:, :, Z[i]]; o, t_ = RI[i][j], RT[i][j]
        s[hit & (s == 1) & (r >= t_) & (r < o + 1.2)] = 4
        s[hit & (s == 4) & (r < t_) & (r >= o - 1.2)] = 1
rep["bark_log"] = dict(blog); save("bark", new, cur); cur = new

# ---- void
new = cur.copy(); a_mm = sp[0] * sp[1]
core = np.zeros(lab.shape, bool)
for z in range(z0, z1 + 1):
    s = cur[:, :, z]
    ins = ndi.binary_fill_holes((s > 0) & (s < 7))
    cl, n = ndi.label((ct[:, :, z] < -700) & ins)
    if not n:
        continue
    ar = np.bincount(cl.ravel(), minlength=n + 1)[1:] * a_mm
    for i in np.nonzero((ar >= 2.5) & (ar <= 70))[0]:
        o = ndi.find_objects(cl == i + 1)[0]; q = cl[o] == i + 1
        w = 2 * ndi.distance_transform_edt(np.pad(q, 1)).max() * sp[0]; xx, yy = np.nonzero(q)
        c = np.cov(np.stack([xx, yy])) if len(xx) > 3 else np.eye(2)
        ev = np.sqrt(np.maximum(np.linalg.eigvalsh(c), .08))
        if w >= 1.5 and ev[1] / ev[0] <= 2.6 and ar[i] >= .5 * np.pi * 4 * ev[0] * ev[1] * a_mm:
            core[o[0], o[1], z][q] = True
cl, n = ndi.label(core, S26); T = []; nref = 0
for i, o in enumerate(ndi.find_objects(cl), 1):
    if o[2].stop - o[2].start < 8:
        continue
    g = tuple(slice(max(s.start - 7, 0), s.stop + 7) for s in o)
    q = cl[g] == i; L = new[g]; rim = ndi.binary_dilation(q, S26) & (ct[g] < wood - 150) & np.isin(L, [3, 5, 6])   # the rim only trades defect classes
    body = q | rim; cn = np.bincount(L[body], minlength=8); tot = cn.sum(); dfx = cn[3] + cn[5] + cn[6]
    if dfx < .3 * tot or max(cn[3], cn[5], cn[6]) >= .97 * tot:
        continue
    sh = ndi.binary_dilation(body, S26, iterations=5) & ~ndi.binary_dilation(body, S26, iterations=1)
    c2 = np.bincount(L[sh], minlength=8); decay = (c2[2] + c2[3]) / max(c2[1:7].sum(), 1)
    ring = ndi.binary_dilation(body, S26, iterations=2) & ~body
    arms = np.count_nonzero((ring & (L == 5)).any((0, 1)) & q.any((0, 1))) / max(np.count_nonzero(q.any((0, 1))), 1)
    if arms > .5:                                                    # the wide middle of a crack, not a tunnel
        continue
    to = 3 if decay > .45 else 6
    # one class for the void must remove class jumps along the log, not add them (a round stretch of a larger rot void or crack does)
    jump = lambda v: int(np.count_nonzero((v[:, :, 1:] != v[:, :, :-1]) & np.isin(v[:, :, 1:], [3, 5, 6]) & np.isin(v[:, :, :-1], [3, 5, 6])))
    j0, best = jump(L), None
    for k in dict.fromkeys((to, int(np.argmax(np.where(np.isin(np.arange(8), [3, 5, 6]), cn[:8], 0))))):
        t_ = np.where(body, np.uint8(k), L)
        if jump(t_) <= .6 * j0:
            best = k; L[body] = k
            break
    if best is None:
        nref += 1
        continue
    to = best
    T.append(dict(z=[o[2].start, o[2].stop - 1], x=(o[0].start + o[0].stop) // 2, y=(o[1].start + o[1].stop) // 2, to=to,
                  was={str(k): int(v) for k, v in enumerate(cn) if v}, decay=round(float(decay), 2)))
del core, cl
rep["tunnels"] = len(T); rep["tunnels_refused"] = nref; rep["tunnel_list"] = sorted(T, key=lambda t: -sum(t["was"].values()))[:40]; save("tunnel", new, cur); cur = new
new = cur.copy(); caps = Counter()
for a in (5, 6, 3):
    cl, n = ndi.label(new == a, S26)
    if not n:
        continue
    sz = np.bincount(cl.ravel())
    for i, o in enumerate(ndi.find_objects(cl), 1):
        if o[2].stop - o[2].start > CAP or sz[i] < 4:
            continue
        g = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in o)
        q = cl[g] == i; up = np.zeros_like(q); up[:, :, 1:] |= q[:, :, :-1]; up[:, :, :-1] |= q[:, :, 1:]
        v = new[g][up & ~q]; fp = np.count_nonzero(q.any(2))
        c = np.bincount(v[np.isin(v, [3, 5, 6])], minlength=8)
        b = int(c.argmax())
        if c[b] >= .4 * fp and b != a:
            G2 = tuple(slice(max(s.start - 4, 0), s.stop + 4) for s in o)
            if np.count_nonzero(new[G2] == b) >= 1.5 * sz[i]:
                new[g][q] = b; caps[f"{a}>{b}"] += 1
rep["caps"] = dict(caps); save("caps", new, cur)
rep["seconds"] = round(time.time() - T0)
(out / f"{case}.json").write_text(json.dumps(rep))
print(case, rep["seconds"], "s", {k: rep[k]["cm3"] for k in ("ignore", "knot", "bark", "tunnel", "caps") if k in rep}, "tunnels", rep["tunnels"], "refused", nref, "bark", dict(blog), "caps", dict(caps))
