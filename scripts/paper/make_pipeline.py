"""The labeling procedure as a diagram (docs/paper/v1/figures/fig_pipeline.pdf). python scripts/paper/make_pipeline.py [--png]
The numbers are those of the text (Section "Labeling procedure"); change both together."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[2] / "docs/paper/v1/figures/fig_pipeline.pdf"
AUTO, HUMAN, DATA = ("#e8eef7", "#4a6fa5"), ("#fdf0dd", "#d08a1d"), ("#f2f2f2", "#777777")
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(10.4, 3.55)); ax.set_xlim(0, 104); ax.set_ylim(0, 35.5); ax.axis("off")


def box(x, y, w, h, title, body, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.9", fc=kind[0], ec=kind[1], lw=1.2))
    ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top", fontsize=8.6, fontweight="bold")
    ax.text(x + w / 2, y + h - (4.4 if "\n" not in title else 6.9), body, ha="center", va="top", fontsize=7.6, linespacing=1.35)


def arrow(a, b, text=None, at=None, style="arc3", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.2, color="#333333", connectionstyle=style, linestyle=ls, shrinkA=0, shrinkB=0))
    if text:
        ax.text(*at, text, fontsize=7.6, ha="center", va="center", color="#333333", linespacing=1.3)


Y, H = 18, 14
box(0, Y + 2, 12, 10, "31 logs", "CT volumes", DATA)
box(15.5, Y, 16, H, "1. Model vote", "teacher and student\n(nnU-Net, five folds each)\nties: healthy wood", AUTO)
box(35, Y, 16, H, "2. Component\ndecisions", "1,004 components\nkept, relabeled\nor deleted", HUMAN)
box(54.5, Y, 16, H, "3. Rules from\nthe CT", "bark layer, crack gap,\n290 rot regions, air,\ninsect galleries", AUTO)
box(74, Y, 16, H, "4. Review\ndrawings", "1,464 clicks, lines and\nareas, read against\nthe CT", HUMAN)
box(93, Y + 2, 11, 10, "Labels", "31 logs, for\nthe benchmark", DATA)
box(63.5, 3, 17.5, 9.5, "5. Derived rules", "from repeated drawings,\nchecked on held-out ones", AUTO)
box(15.5, 3, 16, 9.5, "Hand labels", "21 parts of 5 logs\n(CVAT)", DATA)
box(38, 3, 13, 9.5, "Test labels", "after the rules,\nno drawings", DATA)
box(88, 3, 16, 9.5, "Blind audit", "720 random voxels", HUMAN)
m = Y + H / 2
for a, b in ((12, 15.5), (31.5, 35), (51, 54.5), (70.5, 74), (90, 93)):
    arrow((a, m), (b, m))
arrow((23.5, 12.5), (23.5, Y), "training", (27.6, 15.2))
arrow((79, Y), (77.5, 12.5)); arrow((66.5, 12.5), (64.5, Y), "10 rounds", (72, 15.2))
arrow((58, Y), (51, 8), "same rules", (53.4, 15.2), style="angle,angleA=-90,angleB=0,rad=4")
arrow((31.5, 7.7), (38, 7.7)); arrow((98.5, Y + 2), (98.5, 12.5))
for x, k, t in ((30, AUTO, "automatic"), (46, HUMAN, "decision of the author"), (71, DATA, "data")):
    ax.add_patch(FancyBboxPatch((x, 33.6), 2.4, 1.5, boxstyle="round,pad=0,rounding_size=.3", fc=k[0], ec=k[1], lw=1.1)); ax.text(x + 3.4, 34.3, t, fontsize=7.8, va="center")
fig.subplots_adjust(0.005, 0.01, 0.995, 0.99); fig.savefig(OUT, metadata={"CreationDate": None})
if "--png" in sys.argv:
    fig.savefig(sys.argv[sys.argv.index("--png") + 1], dpi=130)
