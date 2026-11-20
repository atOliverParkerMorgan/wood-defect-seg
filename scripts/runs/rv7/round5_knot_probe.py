"""Round 5 calibration (measure only): which category of `knot.near_bark` the knot voxels under the user's drawings
fall into, on the labels before the bark layer (as `cli._apply_case` builds them).

Categories per knot voxel the step looks at: protected (the user's knot keeps), deep (reaches D_KEEP_MM), band (the step
made it wood), small_kept (failing but in a piece no larger than SMALL_MM), other (failing, outside the zone), and
"below" (deeper than the step looks). Groups: knot voxels under the user's Healthy wood / Bark drawings (wrong knot),
under their Knot drawings (right knot). Also, per 2D piece of kept knot within 4 mm of the bark on each slice of the
drawn frames: its depth p90 and its length along the surface.

python scripts/review2/round5_knot_probe.py CASE [CASE ...]   (cwd: the data repo, compute node)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from round5_probe import pin_voxels  # noqa: E402

from wood_seg.annotation import apply as apply_mod  # noqa: E402
from wood_seg.annotation import knot, knot_review, volumes  # noqa: E402
from wood_seg.annotation import pins as P  # noqa: E402
from wood_seg.annotation.bark.refine import layer_path  # noqa: E402
from wood_seg.annotation.cli import _decided  # noqa: E402


def main():
    for case in sys.argv[1:]:
        d = Path("data/annotation/cases") / case
        D = _decided(d, [], [], 0.7)
        meta, labels = D["meta"], D["labels"]
        axis, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
        layer = volumes.load(layer_path(d / "bark"), np.uint8).data
        protect = apply_mod.kept_mask(D["voters"], D["records"], D["decisions"], knot.KNOT)
        params = knot_review.ruling_params(case)
        import os
        params.update(json.loads(os.environ.get("KNOT_OVERRIDE", "{}")))
        sp2 = tuple(float(z) for k, z in enumerate(zooms) if k != axis)
        sp3 = (float(zooms[axis]),) + sp2
        lin, s, bark, zone, rim, shape2d = knot._collect(labels, layer, axis, sp2, params)
        idx = knot._index(lin, shape2d, axis)
        prot = protect[idx]
        pairs = knot._pairs(lin, shape2d, sp3)
        deep = knot._reach(s, s >= params["D_KEEP_MM"], pairs, params)
        upper = s <= params["Z_BAND_MM"]
        deep &= ~upper | knot._cross(s, deep & ~upper, pairs, params)
        failing = zone & ~deep & ~prot
        small = knot._small_pieces(lin, failing, pairs, shape2d, sp3, params["SMALL_MM"])
        band = failing & ~small
        band |= knot._grow(band, rim & ~deep & ~prot, pairs)
        cat = np.full(len(lin), "other", object)
        cat[deep] = "deep"
        cat[failing & small] = "small_kept"
        cat[band] = "band"
        cat[prot] = "protected"
        cat[bark & ~band] = np.where(cat[bark & ~band] == "other", "in_bark", cat[bark & ~band])
        catv = {}
        for k, c in zip(zip(*idx), cat):
            catv[k] = c
        print(f"=== {case} params Z_BAND {params['Z_BAND_MM']} D_KEEP {params['D_KEEP_MM']} SMALL {params['SMALL_MM']}; "
              f"collected {len(lin)}: " + ", ".join(f"{c} {int((cat == c).sum())}" for c in np.unique(cat))
              + f"; voxel {float(np.prod(zooms)):.4f} mm3; knot before the step {int((labels == knot.KNOT).sum())}", flush=True)
        for want, names in (("wrong knot (drawn wood/bark)", ("Healthy wood", "Bark")), ("right knot (drawn knot)", ("Knot",))):
            tot = {}
            for pin in P.load(case):
                if pin["target"] not in names:
                    continue
                v = pin_voxels(pin, zooms)
                v = v[np.all((v >= 0) & (v < labels.shape), axis=1)]
                v = v[labels[tuple(v.T)] == knot.KNOT]
                per = {}
                for p in map(tuple, v):
                    c = catv.get(p, "below")
                    per[c] = per.get(c, 0) + 1
                    tot[c] = tot.get(c, 0) + 1
                if per:
                    print(f"   #{pin['n']} {pin['target']}: {per}")
            print(f"  {want}: {tot}", flush=True)


if __name__ == "__main__":
    main()
