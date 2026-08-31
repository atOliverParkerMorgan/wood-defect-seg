#!/usr/bin/env python3
"""Generate the training-process figures for docs/thesis/dataset_paper/.

Reads nnU-Net's per-epoch log lines straight out of ``slurm_logs/`` and writes two
PDFs into the paper's ``images/`` directory:

* ``fig_tversky_divergence.pdf`` -- the e09_focal_tversky collapse: training loss and
  per-class pseudo-Dice against epoch, showing the run trains normally through epoch 39,
  collapses at 40, and goes non-finite at 141.
* ``fig_insect_curves.pdf`` -- insect-damage pseudo-Dice against epoch. The additions that
  target the rare classes sit on top of the reference; the configurations that REMOVE part
  of the reference loss fall below it. That is the screen's only real per-class signal, and
  it runs the opposite way to the one a last-epoch snapshot suggests.

Vector PDF rather than PNG so the figures stay sharp in the typeset paper.

Usage (from the repo root):
    poetry run python scripts/plot_training.py
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LOG_DIR = Path("slurm_logs")
OUT_DIR = Path("docs/thesis/dataset_paper/images")

# nnU-Net logs these six foreground classes, in this order.
CLASSES = ["Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage"]
INSECT = 5

RUNS = {
    "e01_plain_dcce": "wood-exp_8844_0.log",
    "e02_baseline": "wood-exp_8844_1.log",
    "e03_no_skel": "wood-exp_8844_2.log",
    "e04_rare_w20": "wood-exp_8844_3.log",
    "e05_boundary": "wood-exp_8844_4.log",
    "e06_blob": "wood-exp_8916_5.log",
    "e07_copy_paste": "wood-exp_8844_6.log",
    "e08_no_mirror": "wood-exp_8844_7.log",
    "e09_focal_tversky": "wood-exp_8917_8.log",
}

# Epoch from which the curves are flat enough to average. Before this the runs are still
# climbing, so a mean that includes the ramp is dominated by convergence speed.
STABLE_FROM = 125

_DICE = re.compile(r"Pseudo dice \[([^\]]+)\]")
_LOSS = re.compile(r"train_loss (-?[\d.]+|nan)")


def _floats(tok: str) -> float:
    return float("nan") if tok == "nan" else float(tok)


def read_run(name: str):
    """Return (per-epoch train loss, per-epoch list of 6 pseudo-Dice values)."""
    text = (LOG_DIR / RUNS[name]).read_text(errors="ignore")
    loss = [_floats(m) for m in _LOSS.findall(text)]
    dice = [[_floats(x.strip()) for x in m.split(",")] for m in _DICE.findall(text)]
    return loss, dice


def plot_divergence(out: Path) -> None:
    loss, dice = read_run("e09_focal_tversky")
    epochs = range(len(loss))
    fig, (ax_l, ax_d) = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True)

    # Losses go non-finite at 141; matplotlib simply breaks the line at nan, which is
    # the honest way to draw it -- no interpolation across the undefined region.
    ax_l.plot(epochs, loss, color="#b3202c", lw=1.2)
    ax_l.axvline(40, color="0.4", ls="--", lw=0.9)
    ax_l.axvline(141, color="0.4", ls=":", lw=0.9)
    ax_l.set_ylabel("training loss")
    ax_l.annotate("collapse (epoch 40)", xy=(40, 3.19), xytext=(60, 9.5), fontsize=8,
                  arrowprops=dict(arrowstyle="->", color="0.4", lw=0.8))
    ax_l.annotate("nan from epoch 141", xy=(141, 14.0), xytext=(155, 11.5), fontsize=8,
                  arrowprops=dict(arrowstyle="->", color="0.4", lw=0.8))
    ax_l.grid(alpha=0.25, lw=0.5)

    for i, cls in enumerate(CLASSES):
        ax_d.plot(range(len(dice)), [d[i] for d in dice], lw=1.0, label=cls)
    ax_d.axvline(40, color="0.4", ls="--", lw=0.9)
    ax_d.set_xlabel("epoch")
    ax_d.set_ylabel("pseudo-Dice")
    ax_d.set_ylim(-0.03, 1.0)
    ax_d.legend(fontsize=7, ncol=3, loc="upper right", framealpha=0.9)
    ax_d.grid(alpha=0.25, lw=0.5)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out}")


def plot_insect(out: Path) -> None:
    """Reference vs one addition that keeps it intact vs two ablations that remove part
    of it. The addition tracks the reference; the ablations sit below it."""
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    styles = {
        "e02_baseline (reference)": ("e02_baseline", "#111111", "-", 1.6),
        "e06_blob": ("e06_blob", "#1f6f8b", "-", 1.2),
        "e03_no_skel": ("e03_no_skel", "#c77b2b", "--", 1.2),
        "e01_plain_dcce": ("e01_plain_dcce", "#b3202c", ":", 1.4),
    }
    w = 20  # per-epoch sd is ~0.05; a 20-epoch window is needed to see anything at all
    for label, (name, colour, ls, lw) in styles.items():
        _, dice = read_run(name)
        series = [d[INSECT] for d in dice]
        smooth = [sum(series[max(0, i - w + 1):i + 1]) / len(series[max(0, i - w + 1):i + 1])
                  for i in range(len(series))]
        ax.plot(range(len(smooth)), smooth, color=colour, ls=ls, lw=lw, label=label)

    ax.axvspan(STABLE_FROM, 250, color="0.85", alpha=0.35, lw=0, zorder=0)
    ax.text(STABLE_FROM + 4, 0.68, "averaging window", fontsize=7, color="0.35",
            va="top")
    ax.set_xlabel("epoch")
    ax.set_ylabel("insect damage pseudo-Dice\n(20-epoch rolling mean)")
    ax.set_ylim(0.0, 0.72)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_divergence(OUT_DIR / "fig_tversky_divergence.pdf")
    plot_insect(OUT_DIR / "fig_insect_curves.pdf")


if __name__ == "__main__":
    main()
