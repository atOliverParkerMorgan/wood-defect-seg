"""Images of the bark boundaries: the QA sheet per log."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from wood_seg.annotation.bark.pipeline import CANDIDATES, BarkResult, slice_of

COLORS = {"D": "orange", "A": "red", "B": "cyan"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def boundary_line(result: BarkResult, i: int, depth: np.ndarray) -> np.ndarray:
    """Closed polyline (row, col voxel coordinates) of a boundary on slice i."""
    part = result.part(i)
    sp = np.array([s for k, s in enumerate(result.spacing) if k != result.axis])
    pts = result.outline[part] + depth[part, None] * result.normal[part] / sp
    return np.vstack([pts, pts[:1]])


def qa_image(ct: np.ndarray, result: BarkResult, out_path: Path, case: str, window: Sequence[float]) -> Path:
    """Six slices along the log, each in full and zoomed where the candidates disagree most."""
    plt = _plt()
    n = len(result.slices)
    picks = sorted(set(np.linspace(0, n - 1, min(6, n)).round().astype(int).tolist())) if n else []
    fig, axes = plt.subplots(4, 3, figsize=(15, 20), dpi=70)
    lo, hi = window
    sp = np.array([s for k, s in enumerate(result.spacing) if k != result.axis])
    for j, ax in enumerate(axes.ravel()):
        ax.axis("off")
        k = j // 6 * 3 + j % 3                      # rows 0/2: full slices, rows 1/3: their zooms
        if k >= len(picks):
            continue
        i = picks[k]
        z = int(result.slices[i])
        sl = slice_of(ct, result.axis, z)
        ax.imshow(sl, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        for c in reversed(CANDIDATES):              # D, the default, on top
            line = boundary_line(result, i, result.depth[c])
            ax.plot(line[:, 1], line[:, 0], color=COLORS[c], lw=0.8, label=c)
        outline = np.vstack([result.outline[result.part(i)], result.outline[result.part(i)][:1]])
        ax.plot(outline[:, 1], outline[:, 0], color="white", lw=0.4)
        part = result.part(i)
        if (j // 3) % 2 == 0:
            ax.set_title(f"slice {z}", fontsize=9)
            if j == 0:
                ax.legend(loc="lower left", fontsize=7)
        else:
            spread = np.ptp(np.stack([result.depth[c][part] for c in CANDIDATES]), axis=0)
            centre = result.outline[part][int(np.argmax(spread))]
            half = 25.0 / sp
            ax.set_xlim(centre[1] - half[1], centre[1] + half[1])
            ax.set_ylim(centre[0] + half[0], centre[0] - half[0])
            ax.set_title(f"slice {z}, 50 mm zoom (largest disagreement)", fontsize=9)
    fig.suptitle(f"{case}: bark boundary candidates (white = outer surface; orange D, red A, cyan B)", fontsize=11)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path




def _sector_rows(result: BarkResult, sector: dict):
    """{slice index i: point rows of the sector on slice i, ordered by angle}."""
    from wood_seg.annotation.bark.pipeline import point_sectors

    ai, zi = point_sectors(result)
    sel = np.flatnonzero((ai == sector["a"]) & (zi == sector["z"]))
    out = {}
    for i in range(len(result.slices)):
        part = result.part(i)
        rows = sel[(sel >= part.start) & (sel < part.stop)]
        if rows.size:
            out[i] = rows[np.argsort(result.angle[rows])]
    return out


def sector_task(ct: np.ndarray, result: BarkResult, sector: dict, out_path: Path, window: Sequence[float]) -> Path:
    """Agent task image: the unwrapped bark ribbon at three slices and a cross-section crop, with the
    candidate boundaries drawn as numbered lines (1..n in the sector's option order)."""
    from wood_seg.annotation.bark import surface
    from wood_seg.annotation.bark.pipeline import DT_MM, STEP_MM, _inplane

    plt = _plt()
    sp = np.array(_inplane(result.spacing, result.axis))
    rows = _sector_rows(result, sector)
    keys = sorted(rows)
    picks = [keys[0], keys[len(keys) // 2], keys[-1]] if keys else []
    thr = surface.air_threshold(ct)
    opts = sector["options"]
    lo, hi = window
    fig = plt.figure(figsize=(12, 9), dpi=80)
    for k, i in enumerate(picks):
        ax = fig.add_subplot(2, 3, k + 1)
        z = int(result.slices[i])
        sl = slice_of(ct, result.axis, z)
        g = surface.slice_geometry(sl, thr, tuple(sp), step_mm=STEP_MM)
        P, _ = surface.profiles(sl, g, tuple(sp), dt_mm=DT_MM)
        r = rows[i] - result.part(i).start
        ax.imshow(P[r].T, cmap="gray", vmin=lo, vmax=hi, aspect="auto", interpolation="nearest",
                  extent=(0, len(r) * STEP_MM, P.shape[1] * DT_MM, 0))
        x = (np.arange(len(r)) + 0.5) * STEP_MM
        for n, c in enumerate(opts):
            ax.plot(x, result.depth[c][rows[i]], color=COLORS[c], lw=1.2)
            ax.text(x[-1], result.depth[c][rows[i]][-1], f" {n + 1}", color=COLORS[c], fontsize=10,
                    va="center", fontweight="bold")
        ax.set_title(f"slice {z}: unwrapped (top = outer surface)", fontsize=9)
        ax.set_xlabel("along the surface (mm)", fontsize=8)
        ax.set_ylabel("depth (mm)", fontsize=8)
    if picks:
        i = picks[len(picks) // 2]
        z = int(result.slices[i])
        ax = fig.add_subplot(2, 1, 2)
        ax.imshow(slice_of(ct, result.axis, z), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        pts = result.outline[rows[i]]
        for n, c in enumerate(opts):
            line = pts + result.depth[c][rows[i], None] * result.normal[rows[i]] / sp
            ax.plot(line[:, 1], line[:, 0], color=COLORS[c], lw=1.2)
            ax.text(line[-1, 1], line[-1, 0], f" {n + 1}", color=COLORS[c], fontsize=11, fontweight="bold")
        margin = 30.0 / sp
        shape = slice_of(ct, result.axis, z).shape
        r0, c0 = np.maximum(pts.min(axis=0) - margin, 0)
        r1, c1 = np.minimum(pts.max(axis=0) + margin, np.array(shape) - 1)
        ax.set_xlim(c0, c1)
        ax.set_ylim(r1, r0)
        bar = 5.0 / sp[1]
        ax.plot([c0 + 3, c0 + 3 + bar], [r1 - 3, r1 - 3], color="white", lw=3)
        ax.set_title(f"cross-section at slice {z} (white bar = 5 mm)", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Which numbered line is the bark/wood boundary? options 1-{len(opts)}, or 'no bark'", fontsize=11)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def thickness_map(result: BarkResult, depth: np.ndarray, out_path: Path, case: str) -> Path:
    """Bark thickness by polar angle (1-degree bins) and position along the log; white = no bark."""
    plt = _plt()
    n = len(result.slices)
    grid = np.full((360, max(n, 1)), np.nan)
    for i in range(n):
        part = result.part(i)
        b = (np.degrees(result.angle[part]) % 360).astype(int)
        s = np.bincount(b, weights=depth[part], minlength=360)
        c = np.bincount(b, minlength=360)
        with np.errstate(invalid="ignore", divide="ignore"):
            grid[:, i] = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    z0 = float(result.slices[0]) * result.spacing[result.axis] if n else 0.0
    z1 = float(result.slices[-1]) * result.spacing[result.axis] if n else 1.0
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_under("white")
    fig, ax = plt.subplots(figsize=(12, 3.2), dpi=80)
    im = ax.imshow(grid, aspect="auto", origin="lower", cmap=cmap, vmin=0.01, vmax=15,
                   extent=(z0, z1, 0, 360), interpolation="nearest")
    fig.colorbar(im, ax=ax, label="bark thickness (mm)")
    ax.set_xlabel("position along the log (mm)")
    ax.set_ylabel("angle (deg)")
    ax.set_title(f"{case}: chosen bark thickness (white = no bark)", fontsize=10)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def overview(ct: np.ndarray, result: BarkResult, depth: np.ndarray, out_path: Path, case: str,
             window: Sequence[float]) -> Path:
    """Six cross-sections along the log with the chosen boundary (red) and the outer surface (white)."""
    plt = _plt()
    n = len(result.slices)
    picks = sorted(set(np.linspace(0, n - 1, min(6, n)).round().astype(int).tolist())) if n else []
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), dpi=80)
    lo, hi = window
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), picks):
        z = int(result.slices[i])
        ax.imshow(slice_of(ct, result.axis, z), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        line = boundary_line(result, i, depth)
        ax.plot(line[:, 1], line[:, 0], color="red", lw=0.7)
        outline = np.vstack([result.outline[result.part(i)], result.outline[result.part(i)][:1]])
        ax.plot(outline[:, 1], outline[:, 0], color="white", lw=0.4)
        ax.set_title(f"slice {z}", fontsize=9)
    fig.suptitle(f"{case}: chosen bark/wood boundary (red) under the outer surface (white)", fontsize=11)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def polar_strips(ct: np.ndarray, result: BarkResult, out_path: Path, case: str, window: Sequence[float]) -> Path:
    """Three slices unwrapped around the log (rings run level, the bark is on top) with D (orange)
    and A (red): which of the two is this log's bark/wood boundary?"""
    from wood_seg.annotation.bark import polar

    plt = _plt()
    n = len(result.slices)
    picks = sorted(set(np.linspace(0, n - 1, 5).round().astype(int)[1:4].tolist())) if n else []
    sp = np.array([s for k, s in enumerate(result.spacing) if k != result.axis])
    lo, hi = window
    fig, axes = plt.subplots(2 * max(len(picks), 1), 1, figsize=(16, 2.6 * 2 * max(len(picks), 1)), dpi=70)
    axes = np.atleast_1d(axes)
    for j, i in enumerate(picks):
        z = int(result.slices[i])
        part = result.part(i)
        fr = polar.frame(result.outline[part], sp)
        off, U = polar.unwrap(slice_of(ct, result.axis, z), sp, fr, 6.0, 30.0)
        deg = np.degrees(fr.theta)
        lines = {}
        for c in ("D", "A"):
            p = result.outline[part] * sp + result.normal[part] * result.depth[c][part, None] - fr.centre
            th = np.arctan2(p[:, 0], p[:, 1]) % (2 * np.pi)
            o = np.argsort(th)
            lines[c] = np.interp(fr.theta, th[o], np.hypot(p[:, 0], p[:, 1])[o], period=2 * np.pi) - fr.rref
        for h in range(2):
            ax = axes[2 * j + h]
            sel = slice(h * len(deg) // 2, (h + 1) * len(deg) // 2)
            ax.imshow(U[:, sel], cmap="gray", vmin=lo, vmax=hi, aspect="auto",
                      extent=(deg[sel][0], deg[sel][-1] + deg[1], off[-1], off[0]))
            for c in ("A", "D"):
                ax.plot(deg[sel], lines[c][sel], color=COLORS[c], lw=0.9)
            ax.set_ylabel("mm", fontsize=8)
            ax.set_title(f"slice {z}, {int(deg[sel][0])}-{int(deg[sel][-1] + 1)} degrees", fontsize=9)
    fig.suptitle(f"{case}: unwrapped (bark on top, rings level). Orange D = under the bark at its grey step, "
                 f"red A = the models", fontsize=11)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
