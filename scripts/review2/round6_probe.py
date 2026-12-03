"""Round 6 calibration (measure only): what the user's drawings of 15-17 Nov (release "2026-11-14") sit on.

python scripts/review2/round6_probe.py bark CASE [CASE ...]     (cwd: the data repo, on a compute node)
python scripts/review2/round6_probe.py voids CASE [CASE ...]

bark: on the slices the new bark/wood drawings reach (every 3rd), in the polar frame of `bark.refine` with the refined
layer of the release: per column the user drew bark in, the drawn bark's bottom against the layer's line (mm under the
smoothed outline); per column the user drew wood up to the surface, the layer's bark there; and the mean grey and ray
texture by depth under the surface, for drawn-bark columns and for the log's other bark columns, with the line's and
the drawings' depths.
voids: per new Insect/Rot pin over Background, Crack or Knot, the 3D components it touches: size, extent in the
cross-section and along the log, depth under the log's outline, the shell's label mix (and outside), and for crack
components whether they reach the surface.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import background, volumes
from wood_seg.annotation import pins as P
from wood_seg.annotation.bark import refine as R
from wood_seg.annotation.bark.pipeline import slice_of
from wood_seg.annotation.bark.surface import air_threshold

S26 = np.ones((3, 3, 3), bool)
NAMES = {v: k for k, v in P.NAMES.items()}
NEW = os.environ.get("NEW_RELEASE", "2026-11-14")   # the release whose drawings are "new" (round 7: 2026-11-18)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from round5_probe import comps_under, pin_voxels  # noqa: E402


def _new_root(case):
    """A pins root with only the case's new pins (layer_hints reads every pins_*.json under a root)."""
    d = Path(tempfile.mkdtemp())
    pins = [p for p in P.load(case) if p.get("release") == NEW]
    (d / "pins_new.json").write_text(json.dumps({"pins": pins}))
    return d


def _q(v, qs=(10, 25, 50, 75, 90)):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return "n=0" if not v.size else f"n={v.size} " + " ".join(f"{np.percentile(v, q):+.1f}" for q in qs)


def bark(case):
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
    ct = volumes.load(meta["ct"]).data
    layer = volumes.load(R.layer_path(d / "bark"), np.uint8).data
    sp = [z for k, z in enumerate(zooms) if k != ax]
    thr = float(air_threshold(ct))
    hints = P.layer_hints(case, P.reach(d, ct.shape[ax]), ct.shape[ax], root=_new_root(case), zooms=zooms)
    print(f"=== {case} bark: {len(hints)} slices with new drawings, rulings stripe={R.read_stripe(case)} "
          f"learn={R.read_learn(case)} dark_band={case in R.DARK_BAND}", flush=True)
    diff, cur_thick, drawn_bot, wood_cur, wood_thick, band_off, seam_off = [], [], [], [], [], [], []
    prof = {"drawn": [], "other": []}
    tex = {"drawn": [], "other": []}
    nrow = int(round(16.0 / R.DR))
    for z in sorted(hints)[::3]:
        L = np.asarray(slice_of(layer, ax, z))
        got = R._polar_slice(R._slab(ct, ax, z), L, sp, thr)
        if got is None:
            continue
        c, th, rs, dep, Pi, lay, surf = got
        wood = lay == R.WOOD
        fw = np.where(wood.any(axis=0), np.argmax(wood, axis=0), -1)
        has = (lay == R.BARK).any(axis=0) & (fw > 0)
        line = np.where(has, dep[np.maximum(fw, 0)], np.nan)
        surf_mm = np.where(surf >= 0, dep[np.maximum(surf, 0)], np.nan)
        polar = [(T, fill, R.unwrap(m.astype(np.uint8), c, th, rs, sp, order=0)[1] > 0)
                 for T, fill, m in R._hint_masks(hints, z, L.shape)]
        bk = np.zeros(Pi.shape, bool)
        for T, fill, A in polar:
            if T == P.BARK:
                bk |= A
        cols = R.drawn_columns(polar, surf)
        dcol = np.flatnonzero(bk.any(axis=0) & (surf >= 0))
        bot = np.full(Pi.shape[1], np.nan)
        bot[dcol] = dep[Pi.shape[0] - 1 - np.argmax(bk[::-1, dcol], axis=0)]
        diff += list(bot[dcol] - np.where(has[dcol], line[dcol], surf_mm[dcol]))
        cur_thick += list((line - surf_mm)[dcol])
        drawn_bot += list((bot - surf_mm)[dcol])
        b = R.band_depth(Pi, surf)
        band_off += list(np.where(b[dcol] > 0, bot[dcol] - dep[np.maximum(b[dcol], 0)], np.nan))
        seam = R.seam_line(Pi, surf, dep, thr)
        seam_off += list(bot[dcol] - seam[dcol])
        w = cols == 1
        wood_cur += list(has[w])
        wood_thick += list((line - surf_mm)[w & has])
        H = Pi - ndi.uniform_filter1d(Pi, 2 * int(round(1.5 * R.N_THETA / 360.0)) + 1, axis=1, mode="wrap")
        other = np.flatnonzero(has & ~bk.any(axis=0) & (surf >= 0))
        for key, cc in (("drawn", dcol), ("other", other)):
            for j in cc[::4]:
                s = int(surf[j])
                if s + nrow < Pi.shape[0]:
                    prof[key].append(Pi[s:s + nrow, j])
                    tex[key].append(np.abs(H[s:s + nrow, j]))
    print(f"  bark-drawn columns: drawn bottom - layer line (mm, p10..p90) {_q(diff)}")
    print(f"  layer bark thickness there {_q(cur_thick)}; drawn bottom under the surface {_q(drawn_bot)}")
    print(f"  drawn bottom - band drop {_q(band_off)}; drawn bottom - seam line {_q(seam_off)}")
    wc = np.asarray(wood_cur, bool)
    print(f"  wood-to-surface columns: {wc.size}, layer bark in {wc.mean() if wc.size else 0:.2f} of them, "
          f"thickness {_q(wood_thick)}")
    for key in prof:
        if not prof[key]:
            continue
        m, t = np.mean(prof[key], axis=0), np.mean(tex[key], axis=0)
        print(f"  {key:5s} n={len(prof[key])} grey by depth 0..16 mm (each 1 mm): "
              + " ".join(f"{v:.0f}" for v in m[::4]))
        print(f"        ray texture |hp| by depth: " + " ".join(f"{v:.0f}" for v in t[::4]), flush=True)


def voids(case):
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
    assert ax == 2, ax
    lab = volumes.load(d / "final" / f"{case}.nii.gz", np.uint8).data
    ct = volumes.load(meta["ct"]).data
    log = background.log_masks(ct, ax, zooms)[0]
    vox = float(np.prod(zooms))
    pad = [int(30 / z) for z in zooms]
    print(f"=== {case} voids", flush=True)
    for pin in sorted((p for p in P.load(case) if p.get("release") == NEW), key=lambda q: q["n"]):
        T = P.NAMES[pin["target"]]
        if T not in (P.INSECT, P.ROT):
            continue
        v = pin_voxels(pin, zooms)
        v = v[np.all((v >= 0) & (v < lab.shape), axis=1)]
        under = np.bincount(lab[tuple(v.T)], minlength=8)
        mix = {NAMES.get(k, str(k))[:5]: int(c) for k, c in enumerate(under) if c}
        print(f"#{pin['n']} f{pin['frame']} -> {pin['target']}: {mix}", flush=True)
        for src, mask in ((P.BACKGROUND, lab == P.BACKGROUND), (P.CRACK, lab == P.CRACK), (P.KNOT, lab == P.KNOT)):
            if not under[src]:
                continue
            o, cs = comps_under(mask, v, pad, lab.shape)
            lg = log[o]
            for c in cs:
                n = int(c.sum())
                w = np.argwhere(c)
                ext = [(w[:, k].max() - w[:, k].min() + 1) * zooms[k] for k in range(3)]
                edge = any(w[:, k].min() == 0 or w[:, k].max() == c.shape[k] - 1 for k in range(3))
                sh = ndi.binary_dilation(c, S26) & ~c
                Lb = lab[o][sh]
                tot = max(int(sh.sum()), 1)
                f = {NAMES[k][:5]: round(float((Lb == k).sum()) / tot, 2) for k in (1, 2, 3, 4, 5, 6) if (Lb == k).any()}
                f["out"] = round(float((sh & ~lg).sum()) / tot, 2)
                dz = np.stack([ndi.distance_transform_edt(np.pad(lg[:, :, z], 1), sampling=zooms[:2])[1:-1, 1:-1]
                               for z in range(lg.shape[2])], 2)
                dc = dz[c]
                g = np.asarray(ct[o], np.float32)[c]
                print(f"   {NAMES[src][:5]} comp {n * vox:.1f} mm3{' (box edge)' if edge else ''} ext "
                      f"{ext[0]:.1f}x{ext[1]:.1f} along {ext[2]:.1f} mm, depth {dc.min():.1f}-{dc.max():.1f} mm, "
                      f"grey med {np.median(g):.0f}; shell {f}")


def ramp(case, layer_file=None):
    """Where between the bark's grey and the wood's the user ends the bark: per column they drew bark in, F = (grey
    at the drawn bottom - bark grey) / (wood grey - bark grey), bark grey the median 1-3 mm under the surface, wood grey
    the median 16-22 mm (grey smoothed over +-1 degree and 1 mm); the same at the layer's line; and for a line put
    where the grey first reaches F (and stays 1 mm), the error against the drawn bottom per F, with F chosen on the
    other stretches of the log (held out by LEARN_GROUP slices). *layer_file*: a layer to measure instead of the case's
    refined one (round 7: the layer of the release the user drew on, backed up before the drawings were applied)."""
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
    ct = volumes.load(meta["ct"]).data
    layer = volumes.load(layer_file or R.layer_path(d / "bark"), np.uint8).data
    sp = [z for k, z in enumerate(zooms) if k != ax]
    thr = float(air_threshold(ct))
    hints = P.layer_hints(case, P.reach(d, ct.shape[ax]), ct.shape[ax], root=_new_root(case), zooms=zooms)
    Fs = np.round(np.arange(0.3, 1.01, 0.05), 2)
    rows = []          # group, F_user, F_line, err_line, err per F, contrast
    r1, r3, w16, w22 = (int(round(m / R.DR)) for m in (1.0, 3.0, 16.0, 22.0))
    stay = int(round(1.0 / R.DR))
    for z in sorted(hints)[::3]:
        L = np.asarray(slice_of(layer, ax, z))
        got = R._polar_slice(R._slab(ct, ax, z), L, sp, thr)
        if got is None:
            continue
        c, th, rs, dep, Pi, lay, surf = got
        sm = ndi.uniform_filter1d(ndi.uniform_filter1d(Pi, 2 * int(round(1.0 * R.N_THETA / 360.0)) + 1, axis=1,
                                                       mode="wrap"), int(round(1.0 / R.DR)), axis=0)
        wood = lay == R.WOOD
        fw = np.where(wood.any(axis=0), np.argmax(wood, axis=0), -1)
        has = (lay == R.BARK).any(axis=0) & (fw > 0)
        bk = np.zeros(Pi.shape, bool)
        for T, fill, m in R._hint_masks(hints, z, L.shape):
            if T == P.BARK:
                bk |= R.unwrap(m.astype(np.uint8), c, th, rs, sp, order=0)[1] > 0
        for j in np.flatnonzero(bk.any(axis=0) & (surf >= 0) & has):
            s = int(surf[j])
            if s + w22 >= Pi.shape[0]:
                continue
            gb, gw = float(np.median(sm[s + r1:s + r3, j])), float(np.median(sm[s + w16:s + w22, j]))
            if abs(gw - gb) < 40:
                continue
            f = (sm[s:s + w16, j] - gb) / (gw - gb)
            ru = int(Pi.shape[0] - 1 - np.argmax(bk[::-1, j])) - s
            rc = int(fw[j]) - s
            if not (0 <= ru < w16 and 0 <= rc < w16):
                continue
            errs = []
            for F in Fs:
                ok = ndi.minimum_filter1d((f >= F).astype(np.uint8), stay, origin=-(stay // 2)) > 0
                ok[:r1 + 2] = False
                k = np.flatnonzero(ok)
                errs.append(((k[0] if k.size else w16) - ru) * R.DR)
            rows.append([z // R.LEARN_GROUP, f[ru], f[rc], (rc - ru) * R.DR, gw - gb] + errs)
    if not rows:
        print(f"=== {case} ramp: no columns")
        return
    A = np.array(rows, float)
    g, Fu, Fc, ec, con, E = A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4], A[:, 5:]
    print(f"=== {case} ramp: {len(A)} drawn-bark columns; wood - bark grey {_q(con)}")
    print(f"  F at the drawn bottom {_q(Fu)}; F at the layer's line {_q(Fc)}")
    print(f"  layer line - drawn bottom (mm) {_q(ec)}; |err| median {np.median(np.abs(ec)):.2f}, within 1.5 mm "
          f"{(np.abs(ec) <= 1.5).mean():.2f}")
    med = np.median(np.abs(E), axis=0)
    print("  per F: |err| median " + " ".join(f"{F:.2f}:{m:.1f}" for F, m in zip(Fs, med)))
    held = []
    for k in np.unique(g):
        tr = g != k
        if not tr.any():
            continue
        best = int(np.argmin(np.median(np.abs(E[tr]), axis=0)))
        held.append((Fs[best], E[~tr, best], ec[~tr]))
    he = np.concatenate([h[1] for h in held])
    hc = np.concatenate([h[2] for h in held])
    print(f"  held out ({len(held)} stretches, F chosen {sorted(set(float(h[0]) for h in held))}): line(F) - drawn "
          f"{_q(he)}; |err| median {np.median(np.abs(he)):.2f}, within 1.5 mm {(np.abs(he) <= 1.5).mean():.2f} "
          f"(layer: {np.median(np.abs(hc)):.2f}, {(np.abs(hc) <= 1.5).mean():.2f})", flush=True)
    # the layer's line moved down by one offset per log, the median of (drawn bottom - line) on the other stretches
    oe, offs = [], []
    for k in np.unique(g):
        tr = g != k
        if tr.any():
            off = -float(np.median(ec[tr]))
            offs.append(off)
            oe.append(ec[~tr] + off)
    oe = np.concatenate(oe)
    print(f"  offset held out (offsets {min(offs):.2f}..{max(offs):.2f} mm): line+offset - drawn {_q(oe)}; |err| median "
          f"{np.median(np.abs(oe)):.2f}, within 1.5 mm {(np.abs(oe) <= 1.5).mean():.2f}; per stretch median "
          f"(line - drawn): " + " ".join(f"{np.median(ec[g == k]):+.1f}" for k in np.unique(g)), flush=True)


def knotcore(case):
    """Decayed knot cores (DUB_35 #24-#28): per slice, the Healthy wood and Crack inside the holes of knot+rot (closed
    over CLOSE_MM): area and mean grey per hole against the log's sound wood, and whether a new Rot drawing covers it;
    over the whole log the volume such holes hold by darkness."""
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
    lab = volumes.load(d / "final" / f"{case}.nii.gz", np.uint8).data
    ct = volumes.load(meta["ct"]).data
    sp = [z for k, z in enumerate(zooms) if k != ax]
    wood_grey = float(np.median(np.asarray(ct)[lab == P.WOOD][::50]))
    drawn = np.zeros(lab.shape, bool)
    for pin in P.load(case):
        if pin.get("release") == NEW and P.NAMES[pin["target"]] == P.ROT:
            v = pin_voxels(pin, zooms)
            v = v[np.all((v >= 0) & (v < lab.shape), axis=1)]
            drawn[tuple(v.T)] = True
    print(f"=== {case} knot cores: sound wood grey {wood_grey:.0f}", flush=True)
    rows = []
    for close_mm in (0.0, 2.0):
        r = int(round(close_mm / sp[0]))
        for z in range(lab.shape[ax]):
            L = np.asarray(slice_of(lab, ax, z))
            kr = (L == P.KNOT) | (L == P.ROT)
            if kr.sum() < 20:
                continue
            m = ndi.binary_closing(kr, np.ones((2 * r + 1, 2 * r + 1), bool)) if r else kr
            hole = ndi.binary_fill_holes(m) & ~m & ((L == P.WOOD) | (L == P.CRACK))
            if not hole.any():
                continue
            C = np.asarray(slice_of(ct, ax, z), np.float32)
            D = np.asarray(slice_of(drawn, ax, z))
            hl, k = ndi.label(hole)
            for i, o in enumerate(ndi.find_objects(hl), 1):
                b = hl[o] == i
                rows.append((close_mm, z, float(b.sum()) * sp[0] * sp[1], float(C[o][b].mean()) - wood_grey,
                             float(D[o][b].mean())))
    if not rows:
        print("  no holes")
        return
    A = np.array(rows)
    for cm in (0.0, 2.0):
        S = A[A[:, 0] == cm]
        dr = S[:, 4] > 0.3
        print(f"  close {cm} mm: holes {len(S)}, {S[:, 2].sum() / 1e3 * zooms[ax]:.2f} cm3; drawn {int(dr.sum())} "
              f"({S[dr, 2].sum() / 1e3 * zooms[ax]:.2f} cm3), their grey - wood {_q(S[dr, 3])}, mm2 {_q(S[dr, 2])}")
        print(f"     undrawn grey - wood {_q(S[~dr, 3])}, mm2 {_q(S[~dr, 2])}")
        for t in (-60, -100, -150, -200):
            for amin in (5.0, 20.0):
                s = (S[:, 3] <= t) & (S[:, 2] >= amin)
                print(f"     darker by {-t} and >= {amin:.0f} mm2: {int(s.sum())} holes {S[s, 2].sum() / 1e3 * zooms[ax]:.2f} cm3, "
                      f"drawn {int((s & dr).sum())}/{int(dr.sum())}", flush=True)


def galleries(case):
    """The Background left inside the log under the bark (shell bark >= 20 %, outside < 20 %) and its clear-air pieces:
    per piece the median and max over its slices of its in-plane extent, its length along the log, its depth under the
    surface, whether a new Insect drawing touches it; the volume a rule 'median per-slice extent <= t' would make Insect
    for a few t, against the drawn volume."""
    from wood_seg.annotation import voids as V
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
    lab = volumes.load(d / "final" / f"{case}.nii.gz", np.uint8).data
    ct = volumes.load(meta["ct"]).data
    log = background.log_masks(ct, ax, zooms)[0]
    vox = float(np.prod(zooms))
    thr = float(air_threshold(ct))
    clear = (V.air_level(ct, log) + thr) / 2.0
    drawn = np.zeros(lab.shape, bool)
    for pin in P.load(case):
        if pin.get("release") == NEW and P.NAMES[pin["target"]] == P.INSECT:
            v = pin_voxels(pin, zooms)
            v = v[np.all((v >= 0) & (v < lab.shape), axis=1)]
            drawn[tuple(v.T)] = True
    drawn = ndi.binary_dilation(drawn, S26)
    bg = log & (lab == P.BACKGROUND)
    cl, n = ndi.label(bg, S26)
    grown = ndi.grey_dilation(cl, footprint=S26)
    sh = (grown > 0) & (cl == 0)
    tot = np.bincount(grown[sh], minlength=n + 1).clip(1)
    barks = np.bincount(grown[sh & (lab == P.BARK)], minlength=n + 1) / tot
    outs = np.bincount(grown[sh & ~log], minlength=n + 1) / tot
    del grown, sh
    ub = (barks >= 0.2) & (outs < 0.2)
    ub[0] = False
    air = ub[cl] & (np.asarray(ct) <= clear)
    pl, m = ndi.label(air, S26)
    print(f"=== {case} galleries: under-bark comps {int(ub.sum())} ({np.bincount(cl.ravel(), minlength=n + 1)[ub].sum() * vox / 1e3:.2f} cm3), "
          f"clear-air pieces {m}; drawn voxels {int(drawn.sum())}", flush=True)
    del cl
    rows = []
    surf = None
    for j, o in enumerate(ndi.find_objects(pl), 1):
        if o is None:
            continue
        c = pl[o] == j
        w = np.argwhere(c)
        z = w[:, 2]
        order = np.argsort(z, kind="stable")
        w, z = w[order], z[order]
        cuts = np.flatnonzero(np.diff(z)) + 1
        ext = []
        for g in np.split(w, cuts):
            ext.append(max(np.ptp(g[:, 0]) + 1, np.ptp(g[:, 1]) + 1) * zooms[0])
        rows.append((float(c.sum()) * vox, float(np.median(ext)), float(max(ext)), (np.ptp(z) + 1) * zooms[2],
                     bool(drawn[o][c].any())))
    if not rows:
        return
    A = np.array(rows)
    dr = A[:, 4] > 0
    print(f"  pieces {len(A)}, drawn {int(dr.sum())} ({A[dr, 0].sum() / 1e3:.2f} cm3 of {A[:, 0].sum() / 1e3:.2f} cm3)")
    for lab_, sel in (("drawn", dr), ("undrawn", ~dr)):
        if sel.any():
            print(f"  {lab_}: mm3 {_q(A[sel, 0])}; median extent {_q(A[sel, 1])}; max extent {_q(A[sel, 2])}; "
                  f"along {_q(A[sel, 3])}")
    for t in (4.0, 6.0, 8.0, 10.0):
        for vmin in (1.0, 5.0):
            s = (A[:, 1] <= t) & (A[:, 0] >= vmin)
            print(f"  rule median extent <= {t:.0f} mm, >= {vmin:.0f} mm3: {int(s.sum())} pieces {A[s, 0].sum() / 1e3:.2f} cm3; "
                  f"drawn kept {int((s & dr).sum())}/{int(dr.sum())} ({A[s & dr, 0].sum() / 1e3:.2f}/{A[dr, 0].sum() / 1e3:.2f} cm3)",
                  flush=True)


def rampall(case, layer_file=None):
    """Where the layer's line sits on the bark-to-wood grey ramp, on every bark column of every 12th slice: F at the line
    (as in `ramp`) and the depth from the line down to where the grey first reaches F 0.8 (the drawn bottoms of
    DUB_24/27/31/34 sat at F 0.7-0.85). On the logs drawn deeper (DUB_23/24/27/28/31/34) that depth was the offset;
    the other logs show whether the same inner bark lies under their line. *layer_file*: the refined layer to read
    (default the case's current one)."""
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
    ct = volumes.load(meta["ct"]).data
    layer = volumes.load(layer_file or R.layer_path(d / "bark"), np.uint8).data
    sp = [z for k, z in enumerate(zooms) if k != ax]
    thr = float(air_threshold(ct))
    r1, r3, w16, w22 = (int(round(m / R.DR)) for m in (1.0, 3.0, 16.0, 22.0))
    stay = int(round(1.0 / R.DR))
    Fl, D8, TH, CON = [], [], [], []
    for z in range(0, ct.shape[ax], 12):
        L = np.asarray(slice_of(layer, ax, z))
        got = R._polar_slice(R._slab(ct, ax, z), L, sp, thr)
        if got is None:
            continue
        c, th, rs, dep, Pi, lay, surf = got
        sm = ndi.uniform_filter1d(ndi.uniform_filter1d(Pi, 2 * int(round(1.0 * R.N_THETA / 360.0)) + 1, axis=1,
                                                       mode="wrap"), int(round(1.0 / R.DR)), axis=0)
        wood = lay == R.WOOD
        fw = np.where(wood.any(axis=0), np.argmax(wood, axis=0), -1)
        has = (lay == R.BARK).any(axis=0) & (fw > 0) & (surf >= 0)
        for j in np.flatnonzero(has)[::4]:
            s = int(surf[j])
            if s + w22 >= Pi.shape[0]:
                continue
            gb, gw = float(np.median(sm[s + r1:s + r3, j])), float(np.median(sm[s + w16:s + w22, j]))
            if abs(gw - gb) < 40:
                continue
            f = (sm[s:s + w16, j] - gb) / (gw - gb)
            rc = int(fw[j]) - s
            if not 0 <= rc < w16:
                continue
            ok = ndi.minimum_filter1d((f >= 0.8).astype(np.uint8), stay, origin=-(stay // 2)) > 0
            ok[:r1 + 2] = False
            k = np.flatnonzero(ok)
            Fl.append(f[rc])
            D8.append(((k[0] if k.size else w16) - rc) * R.DR)
            TH.append(rc * R.DR)
            CON.append(gw - gb)
    if not Fl:
        print(f"=== {case} rampall: no columns")
        return
    print(f"=== {case} rampall: {len(Fl)} columns; bark thickness {_q(TH)}; wood - bark grey {_q(CON)}")
    print(f"  F at the line {_q(Fl)}; line to F 0.8 (mm) {_q(D8)}", flush=True)


if __name__ == "__main__":
    fn = {"bark": bark, "voids": voids, "galleries": galleries, "ramp": ramp, "knotcore": knotcore, "rampall": rampall}[sys.argv[1]]
    for case in sys.argv[2:]:
        if fn in (rampall, ramp) and ":" in case:           # CASE:LAYER_FILE
            fn(*case.split(":", 1))
        else:
            fn(case)
