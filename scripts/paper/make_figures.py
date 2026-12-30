"""The paper's data figures, rendered from the volumes (run on the cluster, in a job: whole logs are loaded).

    PYTHONPATH=src python scripts/paper/make_figures.py OUT_DIR [--release data/release/final_labels_2026-12-02]
        [--gold data/raw/labels_final_v10] [--logs DUB_36 DUB_16 DUB_13] [--part dub_37_part2]

fig_logs.pdf   one row per log: CT cross-section | its labels | the labels on a plane along the log (true mm scale)
fig_gold.pdf   one gold part: CT | the hand labels | gold v10 (the same labels after the conventions)
fig_pred.pdf   (with --pred) one row per test log: CT | hand labels | gold v10 | a model's prediction, on the gold
               part and slice of that log that show the most defect classes in gold v10 (sum over knot, rot, crack
               and insect of log(1 + voxels)); the logs with the highest such score
    PYTHONPATH=src python scripts/paper/make_figures.py OUT_DIR --figs pred --pred <fold_5>/validation [--rows 3]

A slice is chosen where the log holds the most defect voxels (knot, rot, crack, insect) inside the scored range; the
plane along the log goes through the centre of the cross-section's material. Colours are those of the release's
overview images (scripts/final_labels/qa_log.py).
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
DEFECT = (2, 3, 5, 6)


def gray(ct: np.ndarray) -> np.ndarray:
    return np.clip((ct.astype(np.float32) + 1024) / 1424, 0, 1)


def overlay(ct: np.ndarray, lab: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    g = gray(ct)
    rgb = np.stack([g, g, g], -1)
    m = lab > 0
    rgb[m] = (1 - alpha) * rgb[m] + alpha * COL[np.minimum(lab[m], 7)]
    return rgb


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


def plane_along(vol: np.ndarray, axis: int, fix_axis: int, pos: int) -> np.ndarray:
    """The plane fix_axis = pos, oriented (in-plane coordinate, along the log)."""
    idx = [slice(None)] * 3
    idx[fix_axis] = pos
    p = np.asarray(vol[tuple(idx)])
    rest = [a for a in range(3) if a != fix_axis]
    return p if rest[1] == axis else p.T


def fig_logs(release: Path, logs: list, out: Path):
    rows = []
    for case in logs:
        meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
        lab, zooms = load(release / "logs" / f"{case}.nii.gz", np.uint8)
        ct, _ = load(Path(meta["ct"]), np.int16)
        axis = volumes.infer_log_axis(lab.shape, zooms)
        z = best_slice(lab, axis)
        inpl = [a for a in range(3) if a != axis]
        c2, l2 = np.asarray(slice_of(ct, axis, z)), np.asarray(slice_of(lab, axis, z))
        sl = bbox((l2 > 0) & (l2 != 7))
        rc = np.argwhere((l2 > 0) & (l2 != 7)).mean(0).astype(int)
        # the plane along the log through the material's centre, across the first in-plane axis
        cp = plane_along(ct, axis, inpl[0], int(rc[0]))
        lp = plane_along(lab, axis, inpl[0], int(rc[0]))
        slp = bbox((lp > 0) & (lp != 7))
        slp = (slp[0], slice(None))
        rows.append(dict(case=case, z=z, zmm=z * zooms[axis], c=c2[sl], l=l2[sl], cp=cp[slp], lp=lp[slp],
                         px=(zooms[inpl[1]], zooms[inpl[0]]), pz=(zooms[axis], zooms[inpl[1]])))
        del lab, ct
    fig = plt.figure(figsize=(7.2, 2.35 * len(rows) + 0.45))
    gs = fig.add_gridspec(len(rows), 3, width_ratios=[1, 1, 2.6], wspace=0.04, hspace=0.18)
    for i, r in enumerate(rows):
        h, w = r["c"].shape
        ext = [0, w * r["px"][0], h * r["px"][1], 0]
        for j, img in enumerate([gray(r["c"]), overlay(r["c"], r["l"])]):
            a = fig.add_subplot(gs[i, j])
            a.imshow(img, cmap="gray" if j == 0 else None, extent=ext, interpolation="nearest", vmin=0, vmax=1)
            a.set_xticks([]), a.set_yticks([])
            if j == 0:
                a.set_ylabel(r["case"].replace("_", " "), fontsize=8)
            if i == 0:
                a.set_title(["CT, cross-section", "Labels"][j], fontsize=8)
        hp, wp = r["lp"].shape
        a = fig.add_subplot(gs[i, 2])
        a.imshow(overlay(r["cp"], r["lp"]), extent=[0, wp * r["pz"][0], hp * r["pz"][1], 0], interpolation="nearest")
        a.axvline(r["zmm"], color="w", lw=0.6, ls="--")
        a.set_yticks([])
        a.tick_params(labelsize=6, length=2)
        if i == len(rows) - 1:
            a.set_xlabel("position along the log (mm)", fontsize=7)
        if i == 0:
            a.set_title("Labels on a plane along the log (dashed: the cross-section)", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in range(1, 8)]
    fig.legend(handles, NAMES, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.95, bottom=0.12 if len(rows) < 3 else 0.09)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    return [{k: r[k] for k in ("case", "z")} for r in rows]


def fig_gold(gold: Path, part: str, out: Path):
    ct, zooms = load(Path("data/raw/images") / f"{part}_0000.nii.gz", np.int16)
    hand, _ = load(Path("data/raw/labels") / f"{part}.nii.gz", np.uint8)
    g10, _ = load(gold / f"{part}.nii.gz", np.uint8)
    axis = volumes.infer_log_axis(g10.shape, zooms)
    z = best_slice(np.where(g10 == 7, 0, g10), axis)
    inpl = [a for a in range(3) if a != axis]
    c2, h2, g2 = (np.asarray(slice_of(v, axis, z)) for v in (ct, hand, g10))
    sl = bbox(((g2 > 0) & (g2 != 7)) | (h2 > 0))
    c2, h2, g2 = c2[sl], h2[sl], g2[sl]
    h, w = c2.shape
    ext = [0, w * zooms[inpl[1]], h * zooms[inpl[0]], 0]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75))
    for a, img, t in zip(axs, [gray(c2), overlay(c2, h2), overlay(c2, g2)],
                         ["CT", "Hand labels (as drawn)", "Gold v10 (after the conventions)"]):
        a.imshow(img, cmap="gray", extent=ext, interpolation="nearest", vmin=0, vmax=1)
        a.set_title(t, fontsize=8)
        a.set_xticks([]), a.set_yticks([])
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in range(1, 7)]
    fig.legend(handles, NAMES[:6], loc="lower center", ncol=6, fontsize=7, frameon=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.1, wspace=0.03)
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    return {"part": part, "z": z}


def fig_pred(gold: Path, pred: Path, out: Path, rows: int = 3, label: str = "Baseline prediction"):
    """CT | hand labels | gold v10 | prediction: per test log the gold part and slice that show the most defect classes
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
                a.set_title(["CT", "Hand labels", "Gold v10", label][j], fontsize=8)
        axs[i, 0].set_ylabel(part.replace("_part", ", part "), fontsize=8)
        info.append({"part": part, "z": z})
        del ct, vols
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in range(1, 7)]
    fig.legend(handles, NAMES[:6], loc="lower center", ncol=6, fontsize=7, frameon=False)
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
    ap.add_argument("--logs", nargs="+", default=["DUB_36", "DUB_16", "DUB_13"])
    ap.add_argument("--part", default="dub_37_part2")
    ap.add_argument("--pred", type=Path, help="a model's predictions of the gold parts (fold 5's validation folder)")
    ap.add_argument("--pred-label", default="Baseline prediction")
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--figs", nargs="+", choices=["logs", "gold", "pred"], default=["logs", "gold", "pred"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rec = a.out / "figures.json"
    info = json.loads(rec.read_text()) if rec.exists() else {}
    if "logs" in a.figs:
        info["logs"] = fig_logs(a.release, a.logs, a.out / "fig_logs.pdf")
    if "gold" in a.figs:
        info["gold"] = fig_gold(a.gold, a.part, a.out / "fig_gold.pdf")
    if "pred" in a.figs and a.pred:
        info["pred"] = {"from": str(a.pred), "rows": fig_pred(a.gold, a.pred, a.out / "fig_pred.pdf", a.rows,
                                                             a.pred_label)}
    rec.write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == "__main__":
    main()
