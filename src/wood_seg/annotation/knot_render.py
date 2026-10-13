"""Images for the knot review: what the near-bark knot step removes (bands) and keeps (stubs)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.bark.layer import BARK, OUTSIDE
from wood_seg.annotation.bark.pipeline import BarkResult, slice_of

BAND_RGBA = (0.9, 0.1, 0.1, 0.55)     # removed: becomes Healthy wood
STUB_RGBA = (0.1, 0.8, 0.2, 0.55)     # kept as Knot inside the bark layer
KNOT_COLOR = "magenta"                # knot that stays Knot in the final labels
BARK_COLOR = "yellow"
LEGEND = ("red = knot band removed (becomes wood), green = stub kept as Knot in the bark, magenta = all knot that "
          "stays Knot, yellow = bark layer (model knot inside it that is not a stub becomes Bark and is not drawn)")


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def final_knot(labels, band, stub, layer):
    """The knot the final labels keep: not a removed band, and outside the bark layer unless a stub."""
    return (labels == 2) & ~band & ((layer != BARK) | stub)


def _overlay(ax, band, stub, knot_rest, bark, extent=None):
    rgba = np.zeros(band.shape + (4,))
    rgba[band] = BAND_RGBA
    rgba[stub] = STUB_RGBA
    kw = {"aspect": "auto", "extent": extent} if extent is not None else {}
    ax.imshow(rgba, interpolation="nearest", **kw)
    for m, c in ((knot_rest, KNOT_COLOR), (bark, BARK_COLOR)):
        if m.any() and (~m).any():
            if extent is None:
                ax.contour(m.astype(float), [0.5], colors=[c], linewidths=0.7)
            else:
                ys = np.linspace(extent[2], extent[3], m.shape[0])
                xs = np.linspace(extent[0], extent[1], m.shape[1])
                ax.contour(xs, ys, m.astype(float), [0.5], colors=[c], linewidths=0.7)


def pick_slices(change: np.ndarray, axis: int, candidates: Sequence[int], n: int = 4, min_gap: int = 20) -> List[int]:
    """Slices where the step changes most, at least *min_gap* apart; spread over *candidates* if it changes nothing."""
    counts = np.asarray(change.sum(axis=tuple(k for k in range(3) if k != axis)))
    picked: List[int] = []
    for z in np.argsort(-counts):
        if counts[z] == 0 or len(picked) == n:
            break
        if int(z) in candidates and all(abs(int(z) - p) >= min_gap for p in picked):
            picked.append(int(z))
    if not picked and len(candidates):
        picked = sorted({int(candidates[i]) for i in np.linspace(0, len(candidates) - 1, n).round().astype(int)})
    return sorted(picked)


def strips(ct, labels, band, stub, layer, result: BarkResult, zs: Sequence[int], out_path: Path, case: str,
           window: Sequence[float]) -> Path:
    """Slices unwrapped around the log, bark on top (6 mm outside the smooth outline to 20 mm under it)."""
    from wood_seg.annotation.bark import polar

    plt = _plt()
    axis = result.axis
    sp = np.array([s for k, s in enumerate(result.spacing) if k != axis])
    rows = [z for z in zs if np.any(result.slices == z)] or [int(result.slices[len(result.slices) // 2])]
    fig, axes = plt.subplots(2 * len(rows), 1, figsize=(16, 2.4 * 2 * len(rows)), dpi=70)
    axes = np.atleast_1d(axes)
    for j, z in enumerate(rows):
        i = int(np.nonzero(result.slices == z)[0][0])
        fr = polar.frame(result.outline[result.part(i)], sp)
        off, U = polar.unwrap(slice_of(ct, axis, z), sp, fr, 6.0, 20.0)
        lab = slice_of(labels, axis, z)
        m = {}
        kept = final_knot(lab, slice_of(band, axis, z), slice_of(stub, axis, z), slice_of(layer, axis, z))
        for name, a in (("band", slice_of(band, axis, z)), ("stub", slice_of(stub, axis, z)),
                        ("knot", kept), ("bark", slice_of(layer, axis, z) == BARK)):
            m[name] = polar.unwrap(a.astype(np.float32), sp, fr, 6.0, 20.0, order=0)[1] > 0.5
        deg = np.degrees(fr.theta)
        for h in range(2):
            ax = axes[2 * j + h]
            sel = slice(h * len(deg) // 2, (h + 1) * len(deg) // 2)
            ext = (deg[sel][0], deg[sel][-1] + deg[1], off[-1], off[0])
            ax.imshow(U[:, sel], cmap="gray", vmin=window[0], vmax=window[1], aspect="auto", extent=ext)
            _overlay(ax, m["band"][:, sel], m["stub"][:, sel], m["knot"][:, sel], m["bark"][:, sel], extent=ext)
            ax.set_ylabel("mm", fontsize=8)
            ax.set_title(f"slice {z}, {int(deg[sel][0])}-{int(deg[sel][-1] + 1)} degrees", fontsize=9)
    fig.suptitle(f"{case}: unwrapped, bark on top. {LEGEND}", fontsize=10)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _largest(mask: np.ndarray, k: int):
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return []
    sizes = np.bincount(lab.ravel())[1:]
    objs = ndi.find_objects(lab)
    out = []
    for c in np.argsort(-sizes)[:k]:
        sl = objs[c]
        pts = np.argwhere(lab[sl] == c + 1)
        mid = pts[np.argmin(((pts - pts.mean(0)) ** 2).sum(1))]      # on the piece: a curved band's centroid is not
        out.append((int(sizes[c]), mid + np.array([s.start for s in sl])))
    return out


def spots(ct, labels, band, stub, layer, axis: int, zooms, out_dir: Path, case: str, window: Sequence[float],
          per_kind: int = 2, half_mm: float = 20.0) -> List[dict]:
    """The largest removed bands and kept stubs: a cross-section and a plane along the log through each."""
    plt = _plt()
    zooms = np.asarray(zooms, float)
    other = [k for k in range(3) if k != axis]
    vox = float(np.prod(zooms))
    knot_rest = final_knot(labels, band, stub, layer)
    bark = layer == BARK
    out = []
    for kind, mask in (("band", band), ("stub", stub)):
        for n, (size, cen) in enumerate(_largest(mask, per_kind)):
            z = int(round(cen[axis]))
            sl2 = slice_of(layer, axis, z)
            log = np.argwhere(sl2 != OUTSIDE)
            centre = log.mean(0) if len(log) else np.array(sl2.shape) / 2
            p = np.array([cen[other[0]], cen[other[1]]])
            radial = (p - centre) * zooms[other]
            radial = radial / (np.linalg.norm(radial) + 1e-9)
            t = np.arange(-half_mm, half_mm, 0.25)
            fig, axs = plt.subplots(1, 2, figsize=(10, 5), dpi=80)
            # cross-section
            r0, c0 = (np.round(p - half_mm / zooms[other]).astype(int))
            r1, c1 = (np.round(p + half_mm / zooms[other]).astype(int))
            win = (slice(max(r0, 0), r1), slice(max(c0, 0), c1))
            axs[0].imshow(slice_of(ct, axis, z)[win], cmap="gray", vmin=window[0], vmax=window[1])
            _overlay(axs[0], slice_of(band, axis, z)[win], slice_of(stub, axis, z)[win],
                     slice_of(knot_rest, axis, z)[win], slice_of(bark, axis, z)[win])
            axs[0].set_title(f"cross-section, slice {z}", fontsize=9)
            # plane through the spot along the log axis and the radial direction (outward = right)
            R, Z = np.meshgrid(t, t, indexing="xy")
            coords = [None] * 3
            coords[axis] = cen[axis] + Z / zooms[axis]
            coords[other[0]] = p[0] + R * radial[0] / zooms[other[0]]
            coords[other[1]] = p[1] + R * radial[1] / zooms[other[1]]
            lo = [int(max(np.floor(c.min()) - 1, 0)) for c in coords]
            hi = [int(min(np.ceil(c.max()) + 2, dim)) for c, dim in zip(coords, ct.shape)]
            box = tuple(slice(a, b) for a, b in zip(lo, hi))
            cc = [c - a for c, a in zip(coords, lo)]

            def plane(v, order):
                sub = np.ascontiguousarray(v[box]).astype(np.float32)
                return ndi.map_coordinates(sub, cc, order=order, mode="constant", cval=0)

            axs[1].imshow(plane(ct, 1), cmap="gray", vmin=window[0], vmax=window[1], origin="lower")
            _overlay(axs[1], plane(band, 0) > 0.5, plane(stub, 0) > 0.5, plane(knot_rest, 0) > 0.5, plane(bark, 0) > 0.5)
            axs[1].set_title("along the log (outward = right)", fontsize=9)
            for a in axs:
                a.set_xticks([])
                a.set_yticks([])
            fig.suptitle(f"{case}: {kind} {n + 1}, {size * vox:.0f} mm3. {LEGEND}", fontsize=8)
            fig.tight_layout()
            name = f"spot_{kind}_{n + 1}.png"
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            fig.savefig(Path(out_dir) / name)
            plt.close(fig)
            out.append({"image": name, "kind": kind, "mm3": size * vox})
    return out
