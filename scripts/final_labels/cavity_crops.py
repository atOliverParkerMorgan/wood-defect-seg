"""Crops of every cavity the background step made Background (closed air pocket > 6 mm), for the user's open question.

python cavity_crops.py   (from the data repo, after the final rebuild)  ->  ~/final_run/report/cavities/<log>_<k>.png
Each image: CT and final labels in three planes through the cavity centre, 40 mm across.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from wood_seg.annotation import volumes  # noqa: E402

OUT = Path.home() / "final_run" / "report" / "cavities"
COL = np.array([(0, 0, 0), (0.2, 0.8, 0.2), (0.95, 0.6, 0.1), (0.6, 0.2, 0.85), (0.6, 0.4, 0.2), (1, 0, 0),
                (0, 0.5, 1), (0.5, 0.5, 0.5)])


def crop(vol, centre, axis_fix, half):
    idx = []
    for ax in range(3):
        if ax == axis_fix:
            idx.append(int(centre[ax]))
        else:
            lo = max(int(centre[ax]) - half[ax], 0)
            idx.append(slice(lo, lo + 2 * half[ax]))
    return np.asarray(vol[tuple(idx)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in sorted(p for p in Path("data/annotation/cases").iterdir() if (p / "background.json").exists()):
        cav = json.loads((d / "background.json").read_text())["stats"].get("cavities") or []
        if not cav:
            continue
        meta = json.loads((d / "meta.json").read_text())
        ct = volumes.load(meta["ct"]).data
        lab = volumes.load(d / "final" / f"{d.name}.nii.gz", np.uint8).data
        zooms = meta["zooms"]
        half = [int(20 / z) for z in zooms]
        for k, c in enumerate(sorted(cav, key=lambda x: -x["mm3"])[:6], start=1):
            fig, axs = plt.subplots(2, 3, figsize=(12, 8))
            for j, ax_fix in enumerate((int(meta["axis"]),) + tuple(a for a in range(3) if a != int(meta["axis"]))):
                cimg, limg = crop(ct, c["centre"], ax_fix, half), crop(lab, c["centre"], ax_fix, half)
                g = np.clip((cimg.astype(np.float32) + 1024) / 1424, 0, 1)
                axs[0, j].imshow(g, cmap="gray", aspect="auto")
                rgb = np.stack([g, g, g], -1)
                m = limg > 0
                rgb[m] = 0.55 * rgb[m] + 0.45 * COL[np.minimum(limg[m], 7)]
                axs[1, j].imshow(rgb, aspect="auto")
                axs[0, j].set_title(["cross-section", "along the log", "along the log"][j], fontsize=9)
            for a in axs.ravel():
                a.axis("off")
            fig.suptitle(f"{d.name}: closed cavity {c['mm3'] / 1e3:.1f} cm3, {c['thick_mm']} mm thick, at {c['centre']} "
                         f"(now Background; was Healthy wood {c['wood_mm3'] / 1e3:.1f} cm3)", fontsize=10)
            fig.tight_layout()
            name = f"{d.name}_{k}.png"
            fig.savefig(OUT / name, dpi=60)
            plt.close(fig)
            rows.append({"log": d.name, "image": name, **c})
        del ct, lab
    (OUT / "cavities.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} cavity crops -> {OUT}")


if __name__ == "__main__":
    main()
