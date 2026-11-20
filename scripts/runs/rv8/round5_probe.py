"""Round 5 calibration (measure only): what the user's drawings of 12-14 Nov sit on in the final labels.

python scripts/review2/round5_probe.py CASE [CASE ...]   (cwd: the data repo, on a compute node)

Per new pin (release "2026-11-12"): the label mix under its drawn voxels. Then, for the rules of
docs/superpowers/specs/2026-11-14-round5-design.md:
- rot pins over Crack: per 3D crack component under the pin, its share of voxels within 1/2/3/5 mm of Rot and its
  largest distance from Rot (rule 2);
- insect pins over Background: per Background component inside the log under the pin, mm3, in-plane extent, length
  along the log, its shell mix (wood/bark/rot/crack/outside) (rule 1);
- wood/bark pins over Knot: per knot component under the pin, mm3, depth below the surface (min/max, mm) and distance
  to the bark layer (rule 3); and over the whole log, how many knot pieces within 4 mm of the layer are small or
  shallow.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import background, volumes
from wood_seg.annotation import pins as P
from wood_seg.annotation.bark.layer import BARK as LAYER_BARK
from wood_seg.annotation.bark.refine import layer_path

S26 = np.ones((3, 3, 3), bool)
NAMES = {v: k for k, v in P.NAMES.items()}


def pin_voxels(pin, zooms):
    """The drawn voxels (x, y, z) of a pin on its own slice or plane (no reach along the log)."""
    out = []
    for part in P.parts(pin):
        if P._radial(pin):
            ss, zs = P.area(part["pts"]) if part.get("fill") else P._trace(part["pts"])
            out.append(np.stack(P.plane_voxels(pin, ss, zs, 0), 1))
        else:
            xs, ys = P.area(part["pts"]) if part.get("fill") else \
                (np.array([q[0] for q in part["pts"]]), np.array([q[1] for q in part["pts"]]))
            out.append(np.stack([xs, ys, np.full(len(xs), int(pin["z"]))], 1))
    if not out:
        out = [np.array([[int(pin["x"]), int(pin["y"]), int(pin["z"])]])]
    v = np.unique(np.concatenate(out).astype(int), axis=0)
    return v


def box(v, pad, shape):
    return tuple(slice(max(int(v[:, k].min()) - pad[k], 0), min(int(v[:, k].max()) + pad[k] + 1, shape[k]))
                 for k in range(3))


def comps_under(mask, v, pad, shape):
    """Components of *mask* (26-connected, in a box around the pin padded by *pad*) that the pin's voxels touch
    (within one voxel): [(box, component mask)]."""
    o = box(v, pad, shape)
    lab, n = ndi.label(mask[o], S26)
    loc = v - [s.start for s in o]
    hit = set()
    for d in np.argwhere(np.ones((3, 3, 3))) - 1:
        q = loc + d
        ok = np.all((q >= 0) & (q < lab.shape), axis=1)
        hit |= set(np.unique(lab[tuple(q[ok].T)]).tolist())
    hit.discard(0)
    return o, [lab == i for i in sorted(hit)]


def main():
    for case in sys.argv[1:]:
        d = Path("data/annotation/cases") / case
        meta = json.loads((d / "meta.json").read_text())
        ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
        assert ax == 2, ax
        lab = volumes.load(d / "final" / f"{case}.nii.gz", np.uint8).data
        ct = volumes.load(meta["ct"]).data
        layer = volumes.load(layer_path(d / "bark"), np.uint8).data
        log = background.log_masks(ct, ax, zooms)[0]
        vox = float(np.prod(zooms))
        pad = [int(40 / z) for z in zooms[:2]] + [int(40 / zooms[2])]
        print(f"=== {case} shape {lab.shape} zooms {zooms}", flush=True)
        new = [p for p in P.load(case) if p.get("release") == "2026-11-12"]
        for pin in sorted(new, key=lambda q: q["n"]):
            v = pin_voxels(pin, zooms)
            v = v[np.all((v >= 0) & (v < lab.shape), axis=1)]
            under = np.bincount(lab[tuple(v.T)], minlength=8)
            T = P.NAMES[pin["target"]]
            mix = {NAMES.get(k, str(k))[:5]: int(c) for k, c in enumerate(under) if c}
            print(f"#{pin['n']} f{pin['frame']} {pin.get('view')} -> {pin['target']}: {mix}", flush=True)
            if T == P.ROT and under[P.CRACK]:
                o, cs = comps_under(lab == P.CRACK, v, pad, lab.shape)
                dr = ndi.distance_transform_edt(lab[o] != P.ROT, sampling=zooms)
                for c in cs:
                    dd = dr[c]
                    print(f"   crack comp {c.sum() * vox:.0f} mm3: share within 1/2/3/5 mm of rot "
                          + "/".join(f"{(dd <= t).mean():.2f}" for t in (1, 2, 3, 5)) + f", max {dd.max():.1f} mm")
            if T == P.INSECT and under[P.BACKGROUND]:
                o, cs = comps_under((lab == P.BACKGROUND) & log, v, pad, lab.shape)
                for c in cs:
                    if c.sum() * vox > 50_000:
                        print(f"   bg comp > 50 cm3 (touches the box edge?)")
                        continue
                    sh = ndi.binary_dilation(c, S26) & ~c
                    L, I = lab[o][sh], log[o][sh]
                    tot = max(sh.sum(), 1)
                    f = {n: round(float(((L == k) & I).sum()) / tot, 2) for n, k in
                         (("wood", P.WOOD), ("bark", P.BARK), ("rot", P.ROT), ("crack", P.CRACK), ("insect", P.INSECT),
                          ("knot", P.KNOT))}
                    f["out"] = round(float((~I).sum()) / tot, 2)
                    w = np.argwhere(c)
                    ext = [(w[:, k].max() - w[:, k].min() + 1) * zooms[k] for k in range(3)]
                    best = max(range(c.shape[2]), key=lambda z: c[:, :, z].sum())
                    q = np.argwhere(c[:, :, best]) * zooms[:2]
                    sd = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(q.T)), 0)) if len(q) > 2 else np.zeros(2)
                    lb = layer[o][c]
                    print(f"   bg comp {c.sum() * vox:.1f} mm3 in-plane {ext[0]:.1f}x{ext[1]:.1f} along {ext[2]:.1f} mm, "
                          f"elong {sd[1] / max(sd[0], 1e-3):.1f} width~{np.sqrt(12) * sd[0]:.1f} mm; shell {f}; "
                          f"layer bark {float((lb == LAYER_BARK).mean()):.2f}")
            if T in (P.WOOD, P.BARK) and under[P.KNOT]:
                o, cs = comps_under(lab == P.KNOT, v, pad, lab.shape)
                lg = log[o]
                dep = np.stack([ndi.distance_transform_edt(np.pad(lg[:, :, z], 1), sampling=zooms[:2])[1:-1, 1:-1]
                                for z in range(lg.shape[2])], 2)
                bk = layer[o] == LAYER_BARK
                dl = np.stack([ndi.distance_transform_edt(~bk[:, :, z], sampling=zooms[:2]) if bk[:, :, z].any()
                               else np.full(bk.shape[:2], 99.0) for z in range(bk.shape[2])], 2)
                for c in cs:
                    print(f"   knot comp {c.sum() * vox:.1f} mm3 depth {dep[c].min():.1f}-{dep[c].max():.1f} mm, "
                          f"to layer {dl[c].min():.1f}-{dl[c].max():.1f} mm, in layer {float(bk[c].mean()):.2f}")
        # rule 3 over the log: knot pieces near the layer
        kn = lab == P.KNOT
        if kn.any():
            kl, n = ndi.label(kn, S26)
            bk = layer == LAYER_BARK
            near = np.zeros(lab.shape, bool)
            dep_max = np.zeros(n + 1)
            sizes = np.bincount(kl.ravel(), minlength=n + 1)
            for z in range(lab.shape[2]):
                if not kn[:, :, z].any():
                    continue
                if bk[:, :, z].any():
                    near[:, :, z] = ndi.distance_transform_edt(~bk[:, :, z], sampling=zooms[:2]) <= 4.0
                dz = ndi.distance_transform_edt(np.pad(log[:, :, z], 1), sampling=zooms[:2])[1:-1, 1:-1]
                k = kl[:, :, z]
                np.maximum.at(dep_max, k[k > 0], dz[k > 0])
            touch = np.zeros(n + 1, bool)
            touch[np.unique(kl[near & kn])] = True
            touch[0] = False
            ids = np.flatnonzero(touch)
            mm3 = sizes[ids] * vox
            for a, b in ((50, 8), (50, 12), (200, 8), (20, 6)):
                sel = (mm3 < a) | (dep_max[ids] < b)
                print(f"   knot pieces near layer: {len(ids)}; <{a} mm3 or depth<{b} mm: {int(sel.sum())} pieces "
                      f"{mm3[sel].sum() / 1e3:.2f} cm3 of {mm3.sum() / 1e3:.2f} cm3 (all knot {kn.sum() * vox / 1e3:.1f})")
        # rule 1 over the log: Background components inside the log, closed (no outside / bark shell)
        bgl, n = ndi.label((lab == P.BACKGROUND) & log, S26)
        sizes = np.bincount(bgl.ravel(), minlength=n + 1) * vox
        grown = ndi.grey_dilation(bgl, footprint=S26)
        shell = (grown > 0) & (bgl == 0)
        outs = np.bincount(grown[shell & ~log], minlength=n + 1)
        barks = np.bincount(grown[shell & (lab == P.BARK)], minlength=n + 1)
        tot = np.bincount(grown[shell], minlength=n + 1).clip(1)
        closed = (outs / tot < 0.2) & (barks / tot < 0.2)
        closed[0] = False
        for cap in (5_000, 20_000, 100_000):
            sel = closed & (sizes <= cap)
            print(f"   closed bg comps <= {cap / 1e3:.0f} cm3: {int(sel.sum())}, {sizes[sel].sum() / 1e3:.2f} cm3; "
                  f"bigger: {int((closed & (sizes > cap)).sum())} ({sizes[closed & (sizes > cap)].sum() / 1e3:.1f} cm3)")
        ub = (barks / tot >= 0.2) & (outs / tot < 0.2)
        ub[0] = False
        print(f"   under-bark comps: {int(ub.sum())}, {sizes[ub].sum() / 1e3:.2f} cm3; <= 1 cm3: "
              f"{int((ub & (sizes <= 1000)).sum())} ({sizes[ub & (sizes <= 1000)].sum() / 1e3:.2f} cm3)", flush=True)


if __name__ == "__main__":
    main()
