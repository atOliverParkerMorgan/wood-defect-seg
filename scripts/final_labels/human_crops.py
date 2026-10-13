"""Step 5 follow-up: crops of the human relabels the final run changed (human_diff.json rows whose labels moved), on
the cross-section where the component is largest: CT, labels before the run, labels after, and the crack codes.

python human_crops.py <log> [<log> ...]   -> ~/final_run/report/human/<id>.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402
from wood_seg.annotation.components import bbox_slices, label_class  # noqa: E402

HOME = Path.home() / "final_run"
COL = np.array([(0, 0, 0), (0.2, 0.8, 0.2), (0.95, 0.6, 0.1), (0.6, 0.2, 0.85), (0.6, 0.4, 0.2), (1, 0, 0),
                (0, 0.5, 1), (0.5, 0.5, 0.5)])
CODE_COL = np.array([(0, 0, 0), (1, 0, 0), (0, 0.5, 1), (1, 1, 0), (0.2, 0.8, 0.2)])   # none crack insect bg wood
PAD = 30


def overlay(ax, img, lab, cols, outline):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    rgba = np.zeros(lab.shape + (4,))
    rgba[..., :3] = cols[lab]
    rgba[..., 3] = np.where(lab > 0, 0.45, 0.0)
    ax.imshow(rgba)
    ax.contour(outline, levels=[0.5], colors="white", linewidths=0.6)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    out = HOME / "report" / "human"
    out.mkdir(parents=True, exist_ok=True)
    for case in sys.argv[1:]:
        rows = [r for r in json.loads((HOME / "qa" / f"{case}.human_diff.json").read_text())
                if r["decision"] == "relabel" and r["before"] != r["after"]]
        if not rows:
            continue
        d = Path("data/annotation/cases") / case
        meta = json.loads((d / "meta.json").read_text())
        axis = int(meta["axis"])
        lo, hi = meta["window"]
        recs = {r["id"]: r for r in json.loads((d / "components.json").read_text())}
        voters = [volumes.load(p, np.uint8).data for p in meta["voters"]]
        ct = volumes.load(meta["ct"]).data
        before = volumes.load(HOME / "final_before" / f"{case}.nii.gz", np.uint8).data
        after = volumes.load(d / "final" / f"{case}.nii.gz", np.uint8).data
        code = volumes.load(d / "crack" / "codes.nii.gz", np.uint8).data
        labs = {}
        for row in rows:
            r = recs[row["id"]]
            c = int(r["cls"])
            if c not in labs:
                labs[c] = label_class(voters, c)[1]
            sl = bbox_slices(r)
            comp = labs[c][sl] == r["k"]
            per = comp.sum(axis=tuple(i for i in range(3) if i != axis))
            z = sl[axis].start + int(np.argmax(per))
            m = np.asarray(slice_of(labs[c], axis, z)) == r["k"]
            rc = np.argwhere(m)
            (r0, c0), (r1, c1) = rc.min(axis=0), rc.max(axis=0)
            r0, c0 = max(r0 - PAD, 0), max(c0 - PAD, 0)
            r1, c1 = min(r1 + PAD + 1, m.shape[0]), min(c1 + PAD + 1, m.shape[1])
            crop = (slice(r0, r1), slice(c0, c1))
            img = np.clip((np.asarray(slice_of(ct, axis, z), np.float32)[crop] - lo) / (hi - lo), 0, 1)
            fig, axs = plt.subplots(1, 4, figsize=(12, 3.4))
            axs[0].imshow(img, cmap="gray", vmin=0, vmax=1)
            axs[0].contour(m[crop], levels=[0.5], colors="yellow", linewidths=0.6)
            axs[0].set_xticks([])
            axs[0].set_yticks([])
            axs[0].set_title("CT (yellow: the component)", fontsize=8)
            overlay(axs[1], img, np.asarray(slice_of(before, axis, z))[crop], COL, m[crop])
            axs[1].set_title("before the final run", fontsize=8)
            overlay(axs[2], img, np.asarray(slice_of(after, axis, z))[crop], COL, m[crop])
            axs[2].set_title("final", fontsize=8)
            overlay(axs[3], img, np.asarray(slice_of(code, axis, z))[crop], CODE_COL, m[crop])
            axs[3].set_title("crack codes (red crack, blue insect, yellow bg, green wood)", fontsize=7)
            fig.suptitle(f"{row['id']}: user {row['decision']} to {row['target']}, slice {z}; "
                         f"after {row['after']}", fontsize=8)
            fig.tight_layout()
            fig.savefig(out / f"{row['id'].replace('|', '_')}.png", dpi=110)
            plt.close(fig)
            print(row["id"], z, flush=True)


if __name__ == "__main__":
    main()
