"""Collect nnU-Net validation summaries across experiments into one comparison table.

nnU-Net writes ``fold_<F>/validation/summary.json`` after each training run. This walks
every ``nnUNetTrainerWoodDefect*`` results folder, pulls the per-class and mean foreground
Dice, and prints a table sorted by mean foreground Dice (best first). With ``--csv`` it also
writes a spreadsheet-friendly file.

Usage (from the repo root, after training):
    poetry run python scripts/collect_results.py
    poetry run python scripts/collect_results.py --fold 0 --csv results_summary.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wood_seg import config
from wood_seg.env import nnunet_dirs


def _mean_fg_dice(summary: dict) -> float:
    """Mean Dice over foreground classes (nnU-Net keys 'mean' by label id as strings)."""
    per_class = summary.get("mean", {})
    dices = [
        v["Dice"]
        for k, v in per_class.items()
        if str(k) != "0" and isinstance(v, dict) and v.get("Dice") is not None
    ]
    return sum(dices) / len(dices) if dices else float("nan")


def _label_name(idx: int) -> str:
    names = config.CLASS_NAMES
    return names[idx] if 0 <= idx < len(names) else str(idx)


def collect(fold: int) -> list[dict]:
    results_root = nnunet_dirs()["nnUNet_results"]
    rows = []
    if not results_root.is_dir():
        print(f"[collect] no results dir yet: {results_root}")
        return rows

    for ds_dir in sorted(results_root.glob("Dataset*")):
        for run_dir in sorted(ds_dir.glob("nnUNetTrainerWoodDefect*")):
            summary = run_dir / f"fold_{fold}" / "validation" / "summary.json"
            trainer = run_dir.name.split("__")[0]
            exp = trainer.replace("nnUNetTrainerWoodDefect_", "")
            if trainer == "nnUNetTrainerWoodDefect":
                exp = "(base)"
            if not summary.is_file():
                rows.append({"experiment": exp, "status": "no summary yet", "mean_fg_dice": None})
                continue
            data = json.loads(summary.read_text(encoding="utf-8"))
            per_class = {
                _label_name(int(k)): round(v["Dice"], 4)
                for k, v in data.get("mean", {}).items()
                if str(k) != "0" and isinstance(v, dict) and v.get("Dice") is not None
            }
            rows.append(
                {
                    "experiment": exp,
                    "status": "done",
                    "mean_fg_dice": round(_mean_fg_dice(data), 4),
                    **per_class,
                }
            )
    rows.sort(key=lambda r: (r["mean_fg_dice"] is None, -(r["mean_fg_dice"] or 0)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--csv", type=Path, default=None, help="Also write a CSV here.")
    args = ap.parse_args()

    rows = collect(args.fold)
    if not rows:
        print("[collect] nothing to report.")
        return

    # union of columns, stable order: identity first, then class columns
    lead = ["experiment", "status", "mean_fg_dice"]
    extra = [k for r in rows for k in r if k not in lead]
    seen = dict.fromkeys(extra)  # preserve first-seen order, dedupe
    cols = lead + list(seen)

    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    header = "  ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-" * len(header))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))

    if args.csv:
        import csv

        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"\n[collect] wrote {args.csv}")


if __name__ == "__main__":
    main()
