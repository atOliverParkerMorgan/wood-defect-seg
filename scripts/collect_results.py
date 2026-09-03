"""Collect nnU-Net validation summaries across experiments into one comparison table.

nnU-Net writes ``fold_<F>/validation/summary.json`` after each training run. This walks
every ``nnUNetTrainerWoodDefect*`` results folder, pulls the per-class and mean foreground
Dice, and prints a table sorted by mean foreground Dice (best first). With ``--csv`` it also
writes a spreadsheet-friendly file.

``--folds N`` aggregates across folds 0..N-1 instead of reading one fold, reporting mean and
standard deviation plus the per-fold values. Two cautions it prints for you:

* A configuration is only comparable to another on the folds BOTH completed. Aggregating
  over different fold subsets silently compares different quantities, which is how a
  0.0014 gap on one fold turned into 0.035 once matched folds were averaged.
* nnU-Net's mean foreground Dice averages over the classes present in that fold's reference.
  Insect damage is absent from dub_11 and dub_5 entirely, so folds holding those logs out
  average over five classes while the rest average over six. The ``n_cls`` column exposes
  this; compare ``mean_fg_dice`` across folds only when ``n_cls`` matches.

Usage (from the repo root, after training):
    poetry run python scripts/collect_results.py
    poetry run python scripts/collect_results.py --fold 0 --csv results_summary.csv
    poetry run python scripts/collect_results.py --folds 5 --csv campaign.csv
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


def collect(fold: int, dataset_id: int | None = None) -> list[dict]:
    results_root = nnunet_dirs()["nnUNet_results"]
    rows = []
    if not results_root.is_dir():
        print(f"[collect] no results dir yet: {results_root}")
        return rows

    for ds_dir in sorted(results_root.glob("Dataset*")):
        if dataset_id is not None and not ds_dir.name.startswith(f"Dataset{dataset_id:03d}_"):
            continue
        for run_dir in sorted(ds_dir.glob("nnUNetTrainerWoodDefect*")):
            summary = run_dir / f"fold_{fold}" / "validation" / "summary.json"
            trainer = run_dir.name.split("__")[0]
            exp = trainer.replace("nnUNetTrainerWoodDefect_", "")
            if trainer == "nnUNetTrainerWoodDefect":
                exp = "(base)"
            if not summary.is_file():
                rows.append({"dataset": ds_dir.name, "experiment": exp, "status": "no summary yet", "mean_fg_dice": None})
                continue
            data = json.loads(summary.read_text(encoding="utf-8"))
            per_class = {
                _label_name(int(k)): round(v["Dice"], 4)
                for k, v in data.get("mean", {}).items()
                if str(k) != "0" and isinstance(v, dict) and v.get("Dice") is not None
            }
            rows.append(
                {
                    "dataset": ds_dir.name,
                    "experiment": exp,
                    "status": "done",
                    "mean_fg_dice": round(_mean_fg_dice(data), 4),
                    **per_class,
                }
            )
    rows.sort(key=lambda r: (r["mean_fg_dice"] is None, -(r["mean_fg_dice"] or 0)))
    return rows


def _experiment_dirs(dataset_id: int | None = None):
    results_root = nnunet_dirs()["nnUNet_results"]
    if not results_root.is_dir():
        return []
    out = []
    for ds_dir in sorted(results_root.glob("Dataset*")):
        if dataset_id is not None and not ds_dir.name.startswith(f"Dataset{dataset_id:03d}_"):
            continue
        for run_dir in sorted(ds_dir.glob("nnUNetTrainerWoodDefect*")):
            trainer = run_dir.name.split("__")[0]
            exp = trainer.replace("nnUNetTrainerWoodDefect_", "")
            if trainer == "nnUNetTrainerWoodDefect":
                exp = "(base)"
            out.append((ds_dir.name, exp, run_dir))
    return out


def collect_folds(n_folds: int, dataset_id: int | None = None) -> list[dict]:
    """One row per (dataset, experiment), aggregated over folds 0..n_folds-1.

    ``dataset_id`` restricts to one ``Dataset<NNN>_*`` tree. Without it, results from
    different dataset ids -- e.g. Dataset001's random sub-volume splits from the original
    screen and Dataset002's real leave-one-log-out splits -- are pooled under the same
    experiment name with no way to tell them apart, which is how a same-named experiment
    ends up with two silently different mean_fg_dice values in one table.
    """
    import statistics

    rows = []
    for ds_name, exp, run_dir in _experiment_dirs(dataset_id):
        per_fold: dict[int, float] = {}
        per_class_runs: dict[str, list[float]] = {}
        class_counts: dict[int, int] = {}
        for f in range(n_folds):
            summary = run_dir / f"fold_{f}" / "validation" / "summary.json"
            if not summary.is_file():
                continue
            data = json.loads(summary.read_text(encoding="utf-8"))
            per_fold[f] = _mean_fg_dice(data)
            fg = {
                k: v for k, v in data.get("mean", {}).items()
                if str(k) != "0" and isinstance(v, dict) and v.get("Dice") is not None
            }
            class_counts[f] = len(fg)
            for k, v in fg.items():
                per_class_runs.setdefault(_label_name(int(k)), []).append(v["Dice"])

        if not per_fold:
            rows.append({"dataset": ds_name, "experiment": exp, "folds": "none", "mean_fg_dice": None})
            continue
        vals = list(per_fold.values())
        n_cls = sorted(set(class_counts.values()))
        row = {
            "dataset": ds_name,
            "experiment": exp,
            "folds": ",".join(str(f) for f in sorted(per_fold)),
            "n": len(vals),
            "mean_fg_dice": round(statistics.fmean(vals), 4),
            "sd": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
            "spread": round(max(vals) - min(vals), 4),
            "n_cls": ",".join(str(c) for c in n_cls),
        }
        for f in sorted(per_fold):
            row[f"fold{f}"] = round(per_fold[f], 4)
        for name, xs in per_class_runs.items():
            row[name] = round(statistics.fmean(xs), 4)
        rows.append(row)

    rows.sort(key=lambda r: (r["mean_fg_dice"] is None, -(r["mean_fg_dice"] or 0)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--folds", type=int, default=None,
                    help="Aggregate over folds 0..N-1 instead of reading a single fold.")
    ap.add_argument("--csv", type=Path, default=None, help="Also write a CSV here.")
    ap.add_argument(
        "--dataset-id", type=int, default=None,
        help="Restrict to one Dataset<NNN>_* results tree, e.g. 2 for the leave-one-log-out "
             "campaign. Without this, results from different dataset ids/protocols (e.g. "
             "Dataset001's random sub-volume splits vs Dataset002's real leave-one-log-out "
             "splits) are pooled under the same experiment name -- check the new 'dataset' "
             "column before trusting a row that isn't filtered this way.",
    )
    args = ap.parse_args()

    rows = (
        collect_folds(args.folds, args.dataset_id)
        if args.folds
        else collect(args.fold, args.dataset_id)
    )
    if not rows:
        print("[collect] nothing to report.")
        return

    if args.folds:
        counts = {r.get("folds") for r in rows if r.get("mean_fg_dice") is not None}
        if len(counts) > 1:
            print(
                "[collect] NOTE: experiments completed different fold sets "
                f"({sorted(c for c in counts if c)}). Compare only on shared folds.\n"
            )
        cls_sets = {r.get("n_cls") for r in rows if r.get("n_cls")}
        if any("," in (c or "") for c in cls_sets):
            print(
                "[collect] NOTE: mean_fg_dice was averaged over a varying number of classes "
                "across folds (see n_cls). Insect damage is absent from dub_11 and dub_5, so "
                "those folds score five classes, not six.\n"
            )

    # union of columns, stable order: identity first, then class columns
    lead = ["dataset", "experiment", "status", "mean_fg_dice"]
    if args.folds:
        lead = ["dataset", "experiment", "n", "folds", "n_cls", "mean_fg_dice", "sd", "spread"]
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
