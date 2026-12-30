"""Round 15: three patterns seen on the whole-length sheets, searched for on one log. Changes nothing.

thin    Crack or Rot that is only a few slices thick along the log (a gallery across the grain is Insect by the conventions)
notch   a sawn notch in the surface (air for 6-60 slices where the outline before and after is wood) and the Bark labelled in it
goon    a crack whose label stops while the dark line in the CT goes on: the section line of the crack near its end is followed
        slice by slice (it may move one voxel a slice) and compared with the same line moved aside
python scan15.py CASE OUT   (LABELS env) -> OUT/CASE.json"""
import json, os, sys, time
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
S26 = np.ones((3, 3, 3), bool); S8 = np.ones((3, 3), bool)

def run_length(m):
    """Length along z of the run each voxel lies in."""
    up = np.zeros(m.shape, np.int16); dn = np.zeros(m.shape, np.int16); n = m.shape[2]
    for k in range(n):
        up[:, :, k] = np.where(m[:, :, k], (up[:, :, k - 1] if k else 0) + 1, 0)
    for k in range(n - 1, -1, -1):
        dn[:, :, k] = np.where(m[:, :, k], (dn[:, :, k + 1] if k < n - 1 else 0) + 1, 0)
    return np.where(m, up + dn - 1, 0)

def thin(ct, lab, sp, valid, maxrun=10):
    rl = run_length(np.isin(lab, (3, 5, 6))); t = np.isin(lab, (3, 5)) & (rl <= maxrun)
    q, n = ndi.label(t, S26); size = np.bincount(q.ravel()); out = []
    for i, o in enumerate(ndi.find_objects(q), 1):
        if size[i] < 60: continue
        e = [(s.stop - s.start) * p for s, p in zip(o, sp)]
        if max(e[0], e[1]) < 4: continue
        g = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in o); m = q[g] == i; ring = ndi.binary_dilation(m, S26) & ~m
        nb = np.bincount(lab[g][ring], minlength=8) / ring.sum(); v = ct[g][m]; k = np.bincount(lab[g][m], minlength=8)
        thick = float((np.isin(lab[g], (3, 5)) & (rl[g] > maxrun) & ring).sum() / ring.sum())
        x, y, z = (int(np.median(a)) + s.start for a, s in zip(np.nonzero(m), g))
        out.append(dict(x=x, y=y, z=z, vox=int(size[i]), rot=int(k[3]), crack=int(k[5]), run=int(np.median(rl[g][m])), ext=[round(a, 1) for a in e], ct=int(np.median(v)), ct10=int(np.percentile(v, 10)),
                        nb={"wood": round(float(nb[1]), 2), "knot": round(float(nb[2]), 2), "bark": round(float(nb[4]), 2), "insect": round(float(nb[6]), 2), "bg": round(float(nb[0]), 2), "thick": round(thick, 2)},
                        end=int(min(o[2].start - valid[0], valid[1] - o[2].stop + 1))))
    return sorted(out, key=lambda r: -r["vox"])

def notch(ct, lab, sp, valid):
    f = 3; c = ct[::f, ::f, valid[0]:valid[1] + 1] > -650; body = np.zeros(c.shape, bool)
    for k in range(c.shape[2]):
        b = ndi.binary_opening(c[:, :, k], iterations=2); q, n = ndi.label(b)
        if n: body[:, :, k] = ndi.binary_fill_holes(ndi.binary_closing(q == np.bincount(q.ravel())[1:].argmax() + 1, iterations=2))
    closed = ndi.binary_closing(np.pad(body, ((0, 0), (0, 0), (70, 70)), mode="edge"), np.ones((1, 1, 61)))[:, :, 70:-70]
    gap = ndi.binary_opening(closed & ~body, np.ones((3, 3, 5))); q, n = ndi.label(gap); out = []
    for i, o in enumerate(ndi.find_objects(q), 1):
        m = q[o] == i; mm3 = m.sum() * f * f * float(np.prod(sp))
        if mm3 < 400: continue
        x, y, z = (int(np.median(a)) + s.start for a, s in zip(np.nonzero(m), o)); full = (slice(max(o[0].start * f - 6, 0), o[0].stop * f + 6), slice(max(o[1].start * f - 6, 0), o[1].stop * f + 6), slice(o[2].start + valid[0], o[2].stop + valid[0]))
        out.append(dict(x=x * f, y=y * f, z=z + valid[0], cm3=round(mm3 / 1000, 2), z0=full[2].start, z1=full[2].stop, box=[full[0].start, full[0].stop, full[1].start, full[1].stop], bark=int((lab[full] == 4).sum())))
    return sorted(out, key=lambda r: -r["cm3"])

def goon(ct, lab, sp, valid):
    cr = lab == 5; q, n = ndi.label(cr, S26); size = np.bincount(q.ravel()); out = []; rng = np.random.default_rng(0)
    cache = {}
    def cmap(k):
        if k not in cache:
            a = np.clip(ct[:, :, max(k - 2, 0):k + 3].astype(np.float32).mean(2), -900, 300); cache[k] = ndi.gaussian_filter(a, 4) - ndi.gaussian_filter(a, .7)
            if len(cache) > 60: cache.pop(next(iter(cache)))
        return cache[k]
    for i, o in enumerate(ndi.find_objects(q), 1):
        if size[i] < 400 or o[2].stop - o[2].start < 25: continue
        for end, dirn in ((o[2].stop - 1, 1), (o[2].start, -1)):
            if (valid[1] - end if dirn > 0 else end - valid[0]) < 12: continue
            k0 = end - dirn * 10; m = q[:, :, k0] == i
            if m.sum() < 8: k0 = end - dirn * 20; m = q[:, :, min(max(k0, 0), lab.shape[2] - 1)] == i
            if m.sum() < 8: continue
            px, py = np.nonzero(m & ndi.binary_dilation(m, S8)); c = np.array([px, py], float); mu = c.mean(1, keepdims=True); u, s, _ = np.linalg.svd(c - mu, full_matrices=False)
            L = (np.ptp(u[:, 0] @ (c - mu)) + 1) * sp[0]
            if L < 4: continue
            nrm = np.array([-u[1, 0], u[0, 0]]); along = u[:, 0]
            t = np.linspace((along @ (c - mu)).min(), (along @ (c - mu)).max(), max(int(L / sp[0]), 5)); pos = mu + along[:, None] * t
            def val(C, sh): return ndi.map_coordinates(C, pos + nrm[:, None] * sh, order=1, mode="nearest").mean()
            sh = 0.; got = []; bad = 0; k = k0
            while valid[0] <= k <= valid[1] and bad < 12 and len(got) < 500:
                C = cmap(k); best = max((sh + d for d in (-1, -.5, 0, .5, 1)), key=lambda s_: val(C, s_)); v = val(C, best)
                ref = np.array([val(C, best + d) for d in (-14, -11, -9, -7, 7, 9, 11, 14)]); zsc = (v - ref.mean()) / (ref.std() + 6)
                on = v > 25 and zsc > 2.5; bad = 0 if on else bad + 1; sh = best if on else sh; got.append((k, float(v), float(zsc), on)); k += dirn
            past = [g for g in got if (g[0] - end) * dirn > 0 and g[3]]
            if len(past) >= 15:
                last = past[-1][0]; pp = mu[:, 0] + nrm * sh; a = [int(round(v)) for v in pp]
                free = np.mean([lab[int(round(pp[0])), int(round(pp[1])), g[0]] == 1 for g in past])
                out.append(dict(x=int(round(mu[0, 0])), y=int(round(mu[1, 0])), z=int(end), dir=dirn, more=int(abs(last - end)), seen=len(past), hu=round(float(np.mean([g[1] for g in past]))), z_score=round(float(np.mean([g[2] for g in past])), 1), before=round(float(np.mean([g[1] for g in got[:10]]))), line_mm=round(L, 1), to=a + [int(last)], wood=round(float(free), 2), vox=int(size[i])))
    return sorted(out, key=lambda r: -r["seen"] * r["line_mm"])

if __name__ == "__main__":
    t0 = time.time(); case, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text()); sp = [float(v) for v in meta["zooms"]]
    lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8); ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
    ok = [z for z in range(lab.shape[2]) if (lab[::4, ::4, z] != 7).all() and lab[::4, ::4, z].any()]; valid = (ok[0], ok[-1])
    r = dict(thin=thin(ct, lab, sp, valid), notch=notch(ct, lab, sp, valid), goon=goon(ct, lab, sp, valid))
    (out / f"{case}.json").write_text(json.dumps(r)); print(case, {k: len(v) for k, v in r.items()}, round(time.time() - t0), "s", flush=True)
