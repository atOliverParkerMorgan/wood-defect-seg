"""Round 15: errors that follow a rule. python fix15.py CASE OUT  (LABELS env = state)  -> OUT/CASE_<step>.npz, CASE.json, CASE.png
Steps, in this order (each reads the result of the one before):
 gall   galleries across the grain (gal15's edits) on the logs that have beetle galleries
 mouth  Crack at the surface that is a few slices thick and has Bark or background above and below -> the class above/below
 air    clear air labelled Wood in the gap under the bark -> the class of that gap
 dome   the big flat ends of knots drawn on a frame interval -> rounded, half inside and half outside (volume about the same)
No step changes a place within 2 mm of a point where the author clicked the present class."""
import json, os, sys, time
from pathlib import Path
import nibabel as nib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path.home() / "r13"))
from scan15 import run_length, S26
BEETLE = {f"DUB_{i}" for i in (14, 16, 17, 18, 22, 36, 40, 4)}; ROT = {f"DUB_{i}" for i in (14, 17, 18, 22)}
NOTGAL = {"DUB_4": [(386, 357, 767), (384, 204, 650), (64, 297, 632)]}
DRY = {f"DUB_{i}" for i in (4, 14, 16, 17, 18, 22, 23, 36, 40)}   # the dried sapwood is itself below -600 here
DOME = dict(DUB_36=[(411, 252, 806), (418, 284, 903), (408, 224, 823)], DUB_15=[(154, 114, 1259), (110, 179, 1192), (156, 99, 1202), (136, 135, 1161)],
            DUB_27=[(422, 303, 240), (426, 356, 240), (456, 311, 333), (428, 364, 295), (162, 419, 1324)], DUB_24=[(312, 427, 1366)], DUB_13=[(385, 137, 518)],
            DUB_2=[(68, 393, 1097)], DUB_12=[(339, 391, 481)], DUB_6=[(302, 238, 99), (283, 238, 339)])
S6 = ndi.generate_binary_structure(3, 1)
def guard(lab, pins, sp, r=2.0):
    """True near a point whose class is the class the voxel has now."""
    g = np.zeros(lab.shape, bool); k = [int(np.ceil(r / s)) for s in sp]
    for x, y, z, c in pins:
        b = tuple(slice(max(v - d, 0), v + d + 1) for v, d in zip((x, y, z), k)); g[b] |= lab[b] == c
    return g
def gall(lab, case, gal):
    if case not in BEETLE or not gal.exists(): return lab
    e = np.load(gal); i = tuple(e[k].astype(int) for k in "xyz"); ok = (lab[i] == e["was"]) & ((e["was"] == 5) | (case in ROT))
    for x, y, z in NOTGAL.get(case, []): ok &= ~((abs(i[0] - x) < 30) & (abs(i[1] - y) < 30) & (abs(i[2] - z) < 15))
    new = lab.copy(); new[tuple(v[ok] for v in i)] = 6; return new
def mouth(lab, G, thin=10):
    c = lab == 5; t = c & (run_length(c) <= thin); q, n = ndi.label(t, S26); new = lab.copy()
    lo, hi = np.zeros_like(lab), np.zeros_like(lab); lo[:, :, 1:] = lab[:, :, :-1]; hi[:, :, :-1] = lab[:, :, 1:]
    for z in range(1, lab.shape[2]): m = t[:, :, z] & t[:, :, z - 1]; lo[:, :, z][m] = lo[:, :, z - 1][m]
    for z in range(lab.shape[2] - 2, -1, -1): m = t[:, :, z] & t[:, :, z + 1]; hi[:, :, z][m] = hi[:, :, z + 1][m]
    ok = t & np.isin(lo, (0, 4)) & np.isin(hi, (0, 4)); share = np.bincount(q.ravel(), ok.ravel(), n + 1) / np.maximum(np.bincount(q.ravel(), minlength=n + 1), 1)
    ok &= (share[q] > .5) & ~G; new[ok] = lo[ok]; return new
def air(lab, ct, G, sp, thr=-600, least=20):
    a = (lab == 1) & (ct < thr) & ~G; core = ndi.binary_opening(a, ndi.generate_binary_structure(3, 1)[:, :, 1:2]); a &= ndi.binary_dilation(core, S6)
    q, n = ndi.label(a, S26); size = np.bincount(q.ravel()); new = lab.copy(); rows = []
    for i, o in enumerate(ndi.find_objects(q), 1):
        if size[i] < least: continue
        g = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in o); m = q[g] == i; k = np.bincount(lab[g][ndi.binary_dilation(m, S26) & ~m], minlength=8); gap = [0, 3, 5, 6]
        if k[0] + k[4] < .1 * k.sum() or k[gap].sum() < 8: continue
        to = gap[int(np.argmax(k[gap]))]; new[g][m] = to; rows.append([int(size[i]), to] + [int(np.mean([s.start, s.stop])) for s in o])
    return new, rows
def dome(lab, G, sp, faces):
    new = lab.copy(); rows = []
    for x, y, z in faces:
        best = None
        for z0 in range(z - 3, z + 4):
            for up in (1, -1):
                f = (lab[:, :, z0] == 2) & (lab[:, :, z0 + up] == 1); q, n = ndi.label(f)
                if not n: continue
                k = np.unique(q[max(x - 6, 0):x + 7, max(y - 6, 0):y + 7]); k = k[k > 0]
                for j in k:
                    a = int((q == j).sum())
                    if best is None or a > best[0]: best = (a, z0, up, q == j)
        if best is None or best[0] * sp[0] * sp[1] < 60: rows.append([x, y, z, "no face"]); continue
        a, z0, up, F = best; K = lab[:, :, z0] == 2; W = K | (np.isin(lab[:, :, z0], (3, 5, 6)) & ndi.binary_closing(K, iterations=6)); dt = ndi.distance_transform_edt(np.pad(W, 1), sampling=sp[:2])[1:-1, 1:-1]   # a check through the knot is not its edge
        R = float(dt[F].max()); H = int(np.clip(R / (2 * sp[2]), 4, 15))
        # half of the knot's length here at most
        z1 = z0; 
        while 0 < z1 < lab.shape[2] - 1 and (lab[:, :, z1][F] == 2).mean() > .5: z1 -= up
        H = min(H, max(abs(z0 - z1) // 2, 1)); n = [0, 0]; Q = lambda part: np.quantile(dt[F], 1 - part)   # the inner `part` of the face
        for s in range(H):
            zi = z0 - up * s; m = F & (new[:, :, zi] == 2) & (dt <= Q(.5 + .5 * (s + .5) / H)) & ~G[:, :, zi]; new[:, :, zi][m] = 1; n[0] += int(m.sum())
            zo = z0 + up * (s + 1)
            if 0 <= zo < lab.shape[2]: m = F & (new[:, :, zo] == 1) & (dt > Q(.5 - .5 * (s + .5) / H)) & ~G[:, :, zo]; new[:, :, zo][m] = 2; n[1] += int(m.sum())
        rows.append([x, y, z0, up, a, round(R, 1), H] + n)
    return new, rows
def save(f, old, new):
    x, y, z = np.nonzero(old != new)
    if len(x): np.savez_compressed(f, x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16), to=new[x, y, z], was=old[x, y, z])
    return len(x)
if __name__ == "__main__":
    from steps_view import pan
    t0 = time.time(); case, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    for f in out.glob(f"{case}_*.npz"): f.unlink()
    meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text()); sp = [float(v) for v in meta["zooms"]]; mm = float(np.prod(sp))
    lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8); ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
    f = Path.home() / f"r13/pins/{case}.npz"; P = np.load(f)["p"].astype(int) if f.exists() else np.zeros((0, 4), int); G = guard(lab, P, sp); r = {}
    a = gall(lab, case, Path.home() / f"r15/gal/{case}.npz"); b = a if case in ("DUB_21", "DUB_30") else mouth(a, G);   # there the seam under the bark is Crack
    c, r["air_"] = air(b, ct, G, sp, -850 if case in DRY else -600); d, r["dome_"] = dome(c, G, sp, DOME.get(case, []))
    for k, u, v in (("1gall", lab, a), ("2mouth", a, b), ("3air", b, c), ("4dome", c, d)): r[k] = round(save(out / f"{case}_{k}.npz", u, v) * mm)
    (out / f"{case}.json").write_text(json.dumps(r)); print(case, r, round(time.time() - t0), "s", flush=True)
    # the biggest places of mouth and air (section + plane), and every dome (plane)
    show = []
    for k, u, v in (("mouth", a, b), ("air", b, c)):
        q, n = ndi.label(ndi.binary_dilation(u != v, S26, iterations=2)); s = np.bincount(q[u != v].ravel(), minlength=n + 1); o = ndi.find_objects(q)
        for i in np.argsort(-s[1:])[:5] + 1:
            if s[i] >= 20: zz = np.bincount(np.nonzero((q == i) & (u != v))[2]); z = int(zz.argmax()); w = np.argwhere((u != v)[:, :, z] & (q[:, :, z] == i)); x, y = w[len(w) // 2]; show.append((k, x, y, z, u, v, int(s[i])))
    for w in r["dome_"]:
        if len(w) > 5: show.append(("dome", w[0], w[1], w[2], c, d, w[-1] + w[-2]))
    if show:
        fig, axs = plt.subplots(5, len(show), figsize=(2.6 * len(show), 13), squeeze=False)
        for j, (k, x, y, z, u, v, n) in enumerate(show):
            h, H = (22, 22) if k != "dome" else (45, 60); g = (slice(max(x - h, 0), x + h), slice(max(y - h, 0), y + h)); s = slice(max(z - H, 0), z + H); win = (-1000, 200) if k != "dome" else (-350, 350)
            pan(axs[0, j], ct[g[0], g[1], z], None, win, 1, f"{case} {k} {n}"); pan(axs[1, j], ct[g[0], g[1], z], u[g[0], g[1], z], win, 1, f"{x},{y},{z}"); pan(axs[2, j], ct[g[0], g[1], z], v[g[0], g[1], z], win, 1, "after")
            pan(axs[3, j], ct[g[0], y, s], u[g[0], y, s], win, "auto", f"plane y={y}"); pan(axs[4, j], ct[g[0], y, s], v[g[0], y, s], win, "auto", "after")
        fig.tight_layout(); fig.savefig(out / f"{case}.png", dpi=50)
