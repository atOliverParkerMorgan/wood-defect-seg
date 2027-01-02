"""The paper's result charts, from the same bench-eval files as make_tables.py (no volumes needed).

    PYTHONPATH=src python scripts/paper/make_plots.py RESULTS_BENCH_DIR [--out docs/paper/v1/generated] [--png]

fig_scaling.pdf  mean Dice over classes 1-6 against the number of training logs, against the test labels and against the
                 hand labels (two panels, one scale each); every run a point, the line through the mean per size
fig_paired.pdf   per-log paired differences in mean Dice for the questions of the paired table, against both
                 references; the band is the claim rule's +-0.01
A series whose runs are not scored yet is left out of the chart (the tables show it as pending). The PDFs carry no
creation date, so regenerating unchanged results leaves them unchanged; --png also writes previews.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tables import FINAL, load, mean  # noqa: E402

from wood_seg.evaluation import benchmark as bm  # noqa: E402

# reference palette (dataviz skill), slots 1-3, validated all-pairs in light mode; a legend and marker shapes name the
# series, so colour is never the only cue
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
PREVIEW = False
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
SIZES = [("4s0", 4), ("4s1", 4), ("8s0", 8), ("8s1", 8), ("16s0", 16)]


def style(a):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(MUTED)
        a.spines[s].set_linewidth(0.6)
    a.tick_params(colors=MUTED, labelsize=7, length=2, width=0.6)
    a.grid(axis="y", color=GRID, lw=0.5)
    a.set_axisbelow(True)


def scaling(R: Path, out: Path):
    series = [
        ("labels 2026-12-02, subsets by stem", BLUE, "o", {n: f"{FINAL}/scale_{n}_{{ref}}.json" for n, _ in SIZES}
         | {"31": f"{FINAL}/official_{{ref}}.json"}),
        ("labels 2026-11-18, random subsets", ORANGE, "s", {n: f"phase1/scale_{n}_{{ref}}.json" for n, _ in SIZES}
         | {"31": "{b05}"}),
    ]
    b05 = {"gold": "v10/d12_b05_pretrained_official.json", "hand": "hand_v1/d12_b05_pretrained_official.json"}
    abl = {"gold": "phase1/labels1013_v10.json", "hand": "phase1/labels1013_hand.json"}
    old = {"gold": "v10", "hand": "hand"}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=False)
    for a, ref, title in zip(axs, ("gold", "hand"), ("Against the test labels", "Against the hand labels")):
        for name, col, mk, files in series:
            pts = []
            for key, path in files.items():
                if path == "{b05}":
                    path = b05[ref]
                else:
                    path = path.format(ref=ref if not path.startswith("phase1/scale") else old[ref])
                r = load(R, path)
                if r is not None:
                    pts.append((31 if key == "31" else int(key.split("s")[0]), mean(r)))
            if len(pts) < 2:
                continue
            xs = sorted({x for x, _ in pts})
            ms = [sum(y for x, y in pts if x == v) / sum(1 for x, _ in pts if x == v) for v in xs]
            a.plot(xs, ms, color=col, lw=2, zorder=2)
            a.scatter([x for x, _ in pts], [y for _, y in pts], s=22, color=col, marker=mk, zorder=3,
                      edgecolors="white", linewidths=1)
            a.scatter([], [], s=22, color=col, marker=mk, label=name)
        r = load(R, abl[ref])
        if r is not None:
            a.scatter([31], [mean(r)], s=30, color=AQUA, marker="D", zorder=3, edgecolors="white", linewidths=1)
            a.scatter([], [], s=30, color=AQUA, marker="D", label="31 logs, labels 2026-10-13 (before the review drawings)")
        a.set_xscale("log", base=2)
        a.set_xticks([4, 8, 16, 31], ["4", "8", "16", "31"])
        a.set_xlim(3.4, 38)
        a.set_xlabel("training logs", fontsize=7, color=TEXT)
        a.set_title(title, fontsize=8, color=TEXT)
        style(a)
    axs[0].set_ylabel("mean Dice, classes 1-6", fontsize=7, color=TEXT)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=300, metadata={"CreationDate": None})       # no date: an unchanged chart is an unchanged file
    if PREVIEW:
        fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)


def paired(R: Path, out: Path):
    from make_tables import ARMS, PAIRS
    files = {k: (g, h) for k, _, g, h in ARMS} | {"abl": ("phase1/labels1013_v10.json", "phase1/labels1013_hand.json")}
    short = {
        "Pretraining (b05 $-$ b05c)": "Pretraining",
        "Thesis recipe (b01 $-$ b02)": "Thesis recipe",
        "31 training logs vs 4 test logs (b02 $-$ teacher)": "31 training logs vs 4 test logs",
        "New labels + pretraining vs student (b05 $-$ student)": "New labels vs 2026-09 student",
        "Review rounds 1--6: labels 2026-11-18 vs 2026-10-13 (b05 $-$ ablation)": "Review rounds 1-6",
        "Review rounds 7--10: labels 2026-12-02 vs 2026-11-18 (baseline $-$ b05)": "Review rounds 7-10",
        "Baseline without DUB\\_10 and 19 (same stem as dub\\_1) vs baseline": "Without DUB_10 and 19 (stem of dub_1)",
    }
    rows = []
    for base, other, q in PAIRS:
        if q not in short:
            continue
        res = []
        for i in (0, 1):
            a, b = load(R, files[base][i]), load(R, files[other][i])
            res.append(bm.paired(a, b)["mean_1_6"] if a and b else None)
        if res[0] is not None:
            rows.append((short[q], res))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 0.42 * len(rows) + 0.8), sharey=True)
    for j, (a, title) in enumerate(zip(axs, ("Against the test labels", "Against the hand labels"))):
        a.axvspan(-0.01, 0.01, color="#f0f0f0", zorder=0)
        a.axvline(0, color=MUTED, lw=0.6, zorder=1)
        for i, (name, res) in enumerate(rows):
            m = res[j]
            if m is None:
                continue
            y = len(rows) - 1 - i
            d = list(m["diff"].values())
            a.scatter(d, [y] * len(d), s=12, color=BLUE, alpha=0.55, zorder=2, edgecolors="none")
            lo, hi = m["ci95"]
            if math.isfinite(lo):
                a.plot([lo, hi], [y, y], color=TEXT, lw=1.2, zorder=3)
            a.scatter([m["mean"]], [y], s=26, color=TEXT, marker="|", zorder=4, linewidths=1.6)
        a.set_title(title, fontsize=8, color=TEXT)
        a.set_xlabel("difference in mean Dice (per test log)", fontsize=7, color=TEXT)
        style(a)
        a.grid(axis="y", visible=False)
        a.grid(axis="x", color=GRID, lw=0.5)
    axs[0].set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=300, metadata={"CreationDate": None})       # no date: an unchanged chart is an unchanged file
    if PREVIEW:
        fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/paper/v1/generated"))
    ap.add_argument("--png", action="store_true", help="also write PNG previews")
    a = ap.parse_args()
    if not any(a.results.glob("*/*.json")) and not any(a.results.glob("*/*/*.json")):
        raise SystemExit(f"no result files under {a.results}: nothing written")
    global PREVIEW
    PREVIEW = a.png
    a.out.mkdir(parents=True, exist_ok=True)
    scaling(a.results, a.out / "fig_scaling.pdf")
    paired(a.results, a.out / "fig_paired.pdf")
    print("wrote fig_scaling.pdf, fig_paired.pdf")


if __name__ == "__main__":
    main()
