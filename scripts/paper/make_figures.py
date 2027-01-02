"""The paper's data figures, rendered from the volumes (run on the cluster, in a job: whole logs are loaded).

    PYTHONPATH=src python scripts/paper/make_figures.py OUT_DIR [--release data/release/final_labels_2026-12-02]
        [--gold data/raw/labels_final_v10] [--logs DUB_36:1350:100 DUB_35:1540:5 DUB_14:240:105] [--part dub_37_part2]

fig_logs.pdf   one row per log: CT cross-section | its labels | the labels on a plane along the log, all at one mm scale.
               A log is CASE[:SLICE[:ANGLE]]: the cross-section and the plane's angle in it (degrees, 0 = horizontal in the
               picture). The default slices were picked by eye as clear examples; without SLICE the slice with the most
               defect voxels is taken. Also runs on a laptop: a release of .seg.nrrd files with the CT in data/release_ct
overview.jpg   (with --figs overview) fig_logs with the log names of the published dataset, for its README
fig_testlabels.pdf   one test part: CT | the hand labels | the test labels (the same labels after the conventions)
fig_pred.pdf   (with --pred) one row per test log: CT | hand labels | test labels | a model's prediction, on the test
               part and slice of that log that show the most defect classes in the test labels (sum over knot, rot, crack
               and insect of log(1 + voxels)); the logs with the highest such score
    PYTHONPATH=src python scripts/paper/make_figures.py OUT_DIR --figs pred --pred <fold_5>/validation [--rows 3]

fig_testlabels shows a slice chosen by eye (--part PART:SLICE); without SLICE, the one with the most defect voxels. The plane
along the log goes through the centre of the cross-section's material. Colours are those of the release's overview images
(scripts/final_labels/qa_log.py), with a light tint on healthy wood so that the scan stays visible.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402

NAMES = ["Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect galleries", "Not scored (scan end)"]
COL = np.array([(0, 0, 0), (0.2, 0.8, 0.2), (0.95, 0.6, 0.1), (0.6, 0.2, 0.85), (0.6, 0.4, 0.2), (1, 0, 0),
                (0, 0.5, 1), (0.5, 0.5, 0.5)])
ALPHA = np.array([0, 0.16, 0.55, 0.6, 0.45, 0.7, 0.85, 0.3])   # how strongly each class tints the scan
DEFECT = (2, 3, 5, 6)
LOGS = ["DUB_36:1350:100", "DUB_35:1540:5", "DUB_14:240:105"]


def gray(ct: np.ndarray) -> np.ndarray:
    return np.clip((ct.astype(np.float32) + 1024) / 1424, 0, 1)


def overlay(ct: np.ndarray, lab: np.ndarray) -> np.ndarray:
    lab = np.minimum(lab, 7)
    a = ALPHA[lab][..., None]
    return (1 - a) * gray(ct)[..., None] + a * COL[lab]


def legend(fig, n: int, fontsize: float = 7, **kw):
    """The first n classes, in the colours they have on wood of average brightness."""
    handles = [plt.Rectangle((0, 0), 1, 1, color=(1 - ALPHA[k]) * 0.62 + ALPHA[k] * COL[k]) for k in range(1, n + 1)]
    fig.legend(handles, NAMES[:n], loc="lower center", fontsize=fontsize, frameon=False, **kw)


def bbox(mask: np.ndarray, pad: int = 6):
    idx = np.argwhere(mask)
    if not idx.size:
        return tuple(slice(None) for _ in mask.shape)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + 1 + pad, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def slice_scores(lab: np.ndarray, axis: int) -> np.ndarray:
    """Per slice (every 4th): defect voxels, rot, crack and insect counted 4 times; 0 where a slice has the ignore label."""
    n = lab.shape[axis]
    score = np.zeros(n)
    for z in range(0, n, 4):
        s = np.asarray(slice_of(lab, axis, z))
        if (s == 7).any():
            continue
        score[z] = np.isin(s, DEFECT).sum() + 3 * np.isin(s, (3, 5, 6)).sum()
    return score


def variety_scores(lab: np.ndarray, axis: int) -> np.ndarray:
    """Per slice (every 4th): sum over knot, rot, crack and insect of log(1 + voxels), so a slice that shows every defect
    class beats one full of a single class; 0 where a slice has the ignore label."""
    n = lab.shape[axis]
    score = np.zeros(n)
    for z in range(0, n, 4):
        s = np.asarray(slice_of(lab, axis, z))
        if (s == 7).any():
            continue
        score[z] = sum(np.log1p(np.count_nonzero(s == c)) for c in DEFECT)
    return score


def best_slice(lab: np.ndarray, axis: int) -> int:
    """The slice with the most defect voxels, among slices that have no ignore label."""
    return int(slice_scores(lab, axis).argmax())


def load(path: Path, dtype):
    img = nib.load(str(path))
    return np.asarray(img.dataobj, dtype=dtype), tuple(float(z) for z in img.header.get_zooms()[:3])


def load_log(release: Path, case: str):
    """CT and labels of a log: the cluster's release (.nii.gz, the CT's path in meta.json), or a .seg.nrrd release with the
    CT in data/release_ct (both in the CT's voxel order)."""
    nii = release / "logs" / f"{case}.nii.gz"
    if nii.exists():
        meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
        lab, zooms = load(nii, np.uint8)
        return load(Path(meta["ct"]), np.int16)[0], lab, zooms
    import nrrd
    ct, zooms = load(Path("data/release_ct") / f"{case}_0000.nii.gz", np.int16)
    lab = nrrd.read(str(release / "logs" / f"{case}.seg.nrrd"), index_order="F")[0]
    if lab.shape != ct.shape:
        raise ValueError(f"{case}: labels {lab.shape}, CT {ct.shape}")
    return ct, lab, zooms


def parse_log(spec: str) -> tuple:
    """CASE[:SLICE[:ANGLE]] -> (case, slice or None, angle)."""
    case, z, deg = (spec.split(":") + ["", ""])[:3]
    return case, int(z) if z else None, float(deg or 0)


def plane_along(vol: np.ndarray, axis: int, centre, deg: float, px, half: float = 260.0) -> tuple:
    """The plane along the log through `centre` (in-plane voxel), at `deg` in the cross-section's picture (0 = horizontal,
    90 = vertical): rows are mm from the centre in steps of 0.5, columns are slices. Also returns which
    rows lie inside the volume."""
    inpl = [a for a in range(3) if a != axis]
    r = np.arange(-half, half, 0.5)
    i = np.round(centre[0] + r * np.sin(np.radians(deg)) / px[0]).astype(int)
    j = np.round(centre[1] + r * np.cos(np.radians(deg)) / px[1]).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < vol.shape[inpl[0]]) & (j < vol.shape[inpl[1]])
    v = np.moveaxis(vol, axis, 2)
    out = np.zeros((len(r), v.shape[2]), vol.dtype)
    out[ok] = v[i[ok], j[ok]]
    return out, ok


def window(img: np.ndarray, px, centre, h: float, w: float, fill) -> np.ndarray:
    """The h x w mm cut-out of a cross-section around `centre` (voxel); `fill` where it leaves the scan."""
    n = [int(round(h / px[0])), int(round(w / px[1]))]
    lo = [int(round(c - k / 2)) for c, k in zip(centre, n)]
    out = np.full(n, fill, img.dtype)
    a = [max(v, 0) for v in lo]
    b = [min(v + k, m) for v, k, m in zip(lo, n, img.shape)]
    out[a[0] - lo[0]:b[0] - lo[0], a[1] - lo[1]:b[1] - lo[1]] = img[a[0]:b[0], a[1]:b[1]]
    return out


def fade_surroundings(ct: np.ndarray, material: np.ndarray, px, full: float = 10.0, none: float = 20.0) -> np.ndarray:
    """A cross-section without the scanner's table: unchanged up to `full` mm outside the log, black from `none` mm."""
    from scipy import ndimage
    ramp = np.clip((none - ndimage.distance_transform_edt(~material, sampling=px)) / (none - full), 0, 1)
    return (-1024 + (ct.astype(np.float32) + 1024) * ramp).astype(ct.dtype)


def log_row(release: Path, spec: str) -> dict:
    case, z, deg = parse_log(spec)
    ct, lab, zooms = load_log(release, case)
    axis = volumes.infer_log_axis(lab.shape, zooms)
    z = best_slice(lab, axis) if z is None else z
    px = [zooms[a] for a in range(3) if a != axis]
    c2, l2 = np.asarray(slice_of(ct, axis, z)), np.asarray(slice_of(lab, axis, z))
    m = np.argwhere((l2 > 0) & (l2 != 7))
    rc, lo, hi = m.mean(0), m.min(0), m.max(0) + 1
    cp, ok = plane_along(ct, axis, rc, deg, px)
    cp[~ok] = -1024
    lp, _ = plane_along(lab, axis, rc, deg, px)
    rim = np.flatnonzero(lp[:, z]) * 0.5 - 260.0                                 # where the plane enters and leaves the log
    sl = bbox((lp > 0) & (lp != 7))[0]
    return dict(case=case, z=z, deg=deg, zmm=z * zooms[axis], ct=fade_surroundings(c2, l2 > 0, px), lab=l2, cp=cp[sl], lp=lp[sl], px=px, dz=zooms[axis],
                centre=rc, mid=(lo + hi) / 2, size=(hi - lo) * px, rim=(rim[0], rim[-1]))


def draw_logs(rows: list, out: Path, names: dict | None = None, width: float = 7.2, dpi: int = 300, size=None,
              fs: float = 8):
    """Every panel at the same mm scale. `size` (inches) centres the picture on a page of that size (a slide)."""
    W = max(r["size"][1] for r in rows) + 12
    L = max(r["lp"].shape[1] * r["dz"] for r in rows)
    H = [max(r["size"][0] + 12, r["lp"].shape[0] * 0.5) for r in rows]
    left, top, bottom, gap, vgap = 0.03 * fs, 0.03 * fs, 0.065 * fs, 0.05, 0.05 + 0.014 * fs
    extra = top + bottom + vgap * (len(rows) - 1)
    s = (width - left - 0.06 - 2 * gap) / (2 * W + L)                              # inches per mm
    if size:
        s = min((size[0] - left - 0.06 - 2 * gap) / (2 * W + L), (size[1] - extra) / sum(H))
    fw, fh = size or (width, sum(H) * s + extra)
    x0 = left + (fw - left - 0.06 - 2 * gap - s * (2 * W + L)) / 2
    y = fh - top - (fh - extra - sum(H) * s) / 2
    fig = plt.figure(figsize=(fw, fh))
    for i, (r, hmm) in enumerate(zip(rows, H)):
        y -= hmm * s
        c, lb = (window(v, r["px"], r["mid"], hmm, W, f) for v, f in ((r["ct"], -1024), (r["lab"], 0)))
        for j, img in enumerate([gray(c), overlay(c, lb), overlay(r["cp"], r["lp"])]):
            wmm = L if j == 2 else W
            a = fig.add_axes([(x0 + j * (W * s + gap)) / fw, y / fh, wmm * s / fw, hmm * s / fh], facecolor="k")
            h, w = (img.shape[0] * 0.5, img.shape[1] * r["dz"]) if j == 2 else (hmm, W)
            dy = (hmm - h) / 2
            a.imshow(img, cmap="gray", extent=[0, w, dy + h, dy], interpolation="antialiased", vmin=0, vmax=1)
            a.set_xlim(0, wmm), a.set_ylim(hmm, 0)
            a.set_yticks([])
            if j < 2:
                a.set_xticks([])
            else:
                a.axvline(r["zmm"], color="w", lw=0.6, ls="--")
                a.tick_params(labelsize=fs - 2, length=2, pad=1.5)
                if i == len(rows) - 1:
                    a.set_xlabel("position along the log (mm)", fontsize=fs - 1, labelpad=2)
            if j == 1:                                                     # ticks: where the plane along the log cuts
                u, v = np.cos(np.radians(r["deg"])), np.sin(np.radians(r["deg"]))
                cx, cy = [W / 2, hmm / 2] + ((r["centre"] - r["mid"]) * r["px"])[::-1]
                for t, d in ((r["rim"][0] - 3, -1), (r["rim"][1] + 3, 1)):
                    a.plot([cx + t * u, cx + (t + 14 * d) * u], [cy + t * v, cy + (t + 14 * d) * v], color="w", lw=1)
            if j == 0:
                a.set_ylabel((names or {}).get(r["case"], r["case"].replace("_", " ")), fontsize=fs)
            if i == 0:
                a.set_title(["CT, cross-section", "Labels", "Labels on the plane along the log"][j], fontsize=fs, pad=3)
        y -= vgap
    legend(fig, 7, fs - 1, ncol=7, handlelength=1.4, columnspacing=1.2, borderaxespad=0.1)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    if out.suffix == ".pdf":
        fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)


def fig_logs(release: Path, logs: list, out: Path, names: dict | None = None):
    rows = [log_row(release, spec) for spec in logs]
    draw_logs(rows, out, names)
    return [{k: r[k] for k in ("case", "z", "deg")} for r in rows]


def fig_gold(gold: Path, spec: str, out: Path):
    """CT | hand labels | test labels of one slice. SPEC is PART[:SLICE]; without a slice, the one with the most defects."""
    part, _, pick = spec.partition(":")
    ct, zooms = load(Path("data/raw/images") / f"{part}_0000.nii.gz", np.int16)
    hand, _ = load(Path("data/raw/labels") / f"{part}.nii.gz", np.uint8)
    g10, _ = load(gold / f"{part}.nii.gz", np.uint8)
    axis = volumes.infer_log_axis(g10.shape, zooms)
    z = int(pick) if pick else best_slice(np.where(g10 == 7, 0, g10), axis)
    inpl = [a for a in range(3) if a != axis]
    c2, h2, g2 = (np.asarray(slice_of(v, axis, z)) for v in (ct, hand, g10))
    sl = bbox(((g2 > 0) & (g2 != 7)) | (h2 > 0))
    c2, h2, g2 = c2[sl], h2[sl], g2[sl]
    h, w = c2.shape
    ext = [0, w * zooms[inpl[1]], h * zooms[inpl[0]], 0]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75))
    for a, img, t in zip(axs, [gray(c2), overlay(c2, h2), overlay(c2, g2)],
                         ["CT", "Hand labels (as drawn)", "Test labels (after the conventions)"]):
        a.imshow(img, cmap="gray", extent=ext, interpolation="nearest", vmin=0, vmax=1)
        a.set_title(t, fontsize=8)
        a.set_xticks([]), a.set_yticks([])
    legend(fig, 6, ncol=6)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.1, wspace=0.03)
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    return {"part": part, "z": z}


def fig_pred(gold: Path, pred: Path, out: Path, rows: int = 3, label: str = "Baseline prediction"):
    """CT | hand labels | test labels | prediction: per test log the part and slice that show the most defect classes
    (variety_scores), the `rows` logs with the highest score."""
    best = {}
    for p in sorted(gold.glob("*.nii.gz")):
        part = p.name[: -len(".nii.gz")]
        if not (pred / p.name).exists():
            continue
        g, zooms = load(p, np.uint8)
        axis = volumes.infer_log_axis(g.shape, zooms)
        sc = variety_scores(g, axis)
        log = part.rsplit("_part", 1)[0]
        if log not in best or sc.max() > best[log][0]:
            best[log] = (float(sc.max()), part, int(sc.argmax()), axis)
        del g
    picked = sorted(best.values(), reverse=True)[:rows]
    fig, axs = plt.subplots(len(picked), 4, figsize=(7.2, 1.95 * len(picked) + 0.4), squeeze=False)
    info = []
    for i, (_, part, z, axis) in enumerate(picked):
        ct, zooms = load(Path("data/raw/images") / f"{part}_0000.nii.gz", np.int16)
        vols = [load(Path("data/raw/labels") / f"{part}.nii.gz", np.uint8)[0],
                load(gold / f"{part}.nii.gz", np.uint8)[0], load(pred / f"{part}.nii.gz", np.uint8)[0]]
        inpl = [a for a in range(3) if a != axis]
        c2 = np.asarray(slice_of(ct, axis, z))
        l2 = [np.asarray(slice_of(v, axis, z)) for v in vols]
        sl = bbox(np.any([(v > 0) & (v != 7) for v in l2], axis=0))
        c2, l2 = c2[sl], [v[sl] for v in l2]
        h, w = c2.shape
        ext = [0, w * zooms[inpl[1]], h * zooms[inpl[0]], 0]
        for j, img in enumerate([gray(c2)] + [overlay(c2, v) for v in l2]):
            a = axs[i, j]
            a.imshow(img, cmap="gray", extent=ext, interpolation="nearest", vmin=0, vmax=1)
            a.set_xticks([]), a.set_yticks([])
            if i == 0:
                a.set_title(["CT", "Hand labels", "Test labels", label][j], fontsize=8)
        axs[i, 0].set_ylabel(part.replace("_part", ", part "), fontsize=8)
        info.append({"part": part, "z": z})
        del ct, vols
    legend(fig, 6, ncol=6)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.95, bottom=0.4 / (1.95 * len(picked) + 0.4) + 0.02,
                        wspace=0.03, hspace=0.06)
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--release", type=Path, default=Path("data/release/final_labels_2026-12-02"))
    ap.add_argument("--gold", type=Path, default=Path("data/raw/labels_final_v10"))
    ap.add_argument("--logs", nargs="+", default=LOGS, help="CASE[:SLICE[:ANGLE]] ...")
    ap.add_argument("--part", default="dub_1_part1:254", help="PART[:SLICE] of fig_testlabels (chosen by eye as a clean example)")
    ap.add_argument("--pred", type=Path, help="a model's predictions of the test parts (fold 5's validation folder)")
    ap.add_argument("--pred-label", default="Baseline prediction")
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--figs", nargs="+", choices=["logs", "gold", "pred", "overview"], default=["logs", "gold", "pred"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rec = a.out / "figures.json"
    info = json.loads(rec.read_text()) if rec.exists() else {}
    if "logs" in a.figs:
        info["logs"] = fig_logs(a.release, a.logs, a.out / "fig_logs.pdf")
    if "overview" in a.figs:
        d = json.loads((Path(__file__).resolve().parents[2] / "configs" / "log_numbers.json").read_text())
        fig_logs(a.release, a.logs, a.out / "overview.jpg", {k: d["format"].format(v) for k, v in d["numbers"].items()})
    if "gold" in a.figs:
        info["gold"] = fig_gold(a.gold, a.part, a.out / "fig_testlabels.pdf")
    if "pred" in a.figs and a.pred:
        info["pred"] = {"from": str(a.pred), "rows": fig_pred(a.gold, a.pred, a.out / "fig_pred.pdf", a.rows,
                                                             a.pred_label)}
    rec.write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == "__main__":
    main()
