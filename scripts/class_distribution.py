"""Count voxels per class across the annotated labels and print the frequency vector.

``configs/dataset.yaml``'s ``class_freqs`` drives the inverse-frequency cross-entropy
weights, and the thesis reports a slightly different vector (knot 1.52 % against 1.4032 %,
crack 0.77 % against 0.8318 %). Neither was reproducible: nothing in the repository computed
either one, so both were hard-coded literals of unknown provenance. This closes that gap.

Usage:
    python scripts/class_distribution.py                      # data/raw/labels
    python scripts/class_distribution.py --labels path/to/dir
    python scripts/class_distribution.py --per-case           # also break down by case
    python scripts/class_distribution.py --yaml               # emit a class_freqs line
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from wood_seg import config


def _source_log(case_id: str) -> str:
    return case_id.rsplit("_part", 1)[0] if "_part" in case_id else case_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, default=Path("data/raw/labels"))
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="Source logs or case ids to skip, matched exactly (not by "
                         "substring, so --exclude dub_3 does not also drop dub_37)")
    ap.add_argument("--per-case", action="store_true", help="Also print a per-case table.")
    ap.add_argument("--yaml", action="store_true", help="Print a pasteable class_freqs line.")
    args = ap.parse_args()

    import nibabel as nib

    drop = set(args.exclude)
    paths = []
    for p in sorted(args.labels.glob("*.nii.gz")):
        cid = p.name[: -len(".nii.gz")]
        if cid in drop or _source_log(cid) in drop:
            continue
        paths.append(p)
    if not paths:
        raise SystemExit(f"[class-dist] no *.nii.gz under {args.labels}")

    n_classes = len(config.CLASS_NAMES)
    totals = np.zeros(n_classes, dtype=np.int64)
    per_case: dict[str, np.ndarray] = {}
    per_log: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(n_classes, dtype=np.int64))

    negatives: dict[str, int] = {}
    over: dict[str, int] = {}
    for path in paths:
        case_id = path.name[: -len(".nii.gz")]
        flat = np.asarray(nib.load(str(path)).dataobj).reshape(-1).astype(np.int64)
        # Some cases carry negative values (an ignore/unlabelled marker, or export noise).
        # They are not a class, so they are excluded from the denominator and reported
        # separately rather than silently folded into background.
        n_neg = int((flat < 0).sum())
        n_over = int((flat >= n_classes).sum())
        if n_neg:
            negatives[case_id] = n_neg
        if n_over:
            over[case_id] = n_over
        counts = np.bincount(flat[(flat >= 0) & (flat < n_classes)], minlength=n_classes)
        totals += counts
        per_case[case_id] = counts
        per_log[case_id.rsplit("_part", 1)[0]] += counts

    grand = int(totals.sum())
    if negatives:
        print("[class-dist] negative labels, excluded from the totals:")
        for k, v in sorted(negatives.items()):
            print(f"    {k}: {v:,}")
    if over:
        print(f"[class-dist] labels at or above {n_classes}, excluded:")
        for k, v in sorted(over.items()):
            print(f"    {k}: {v:,}")
    if negatives or over:
        print()
    print(f"[class-dist] {len(paths)} case(s), {len(per_log)} log(s), {grand:,} voxels\n")
    width = max(len(n) for n in config.CLASS_NAMES)
    print(f"{'idx':>3}  {'class'.ljust(width)}  {'voxels':>16}  {'share':>9}")
    print("-" * (3 + 2 + width + 2 + 16 + 2 + 9))
    for i, name in enumerate(config.CLASS_NAMES):
        pct = 100.0 * totals[i] / grand if grand else 0.0
        print(f"{i:>3}  {name.ljust(width)}  {int(totals[i]):>16,}  {pct:>8.4f}%")

    if args.per_case:
        print("\nper log (share of that log's voxels):")
        for log in sorted(per_log):
            c = per_log[log]
            tot = int(c.sum()) or 1
            shares = "  ".join(f"{config.CLASS_NAMES[i][:4]}={100.0*c[i]/tot:6.3f}" for i in range(n_classes))
            print(f"  {log:<14} {shares}")

        # Absolute counts for the rare classes. A class with zero voxels in a log means
        # that, under leave-one-log-out, the fold holding that log out has no ground truth
        # for the class at all, so nnU-Net's mean foreground Dice for that fold averages
        # over a different set of classes than the other folds do. Fold scores are then not
        # directly comparable, which matters more than it sounds at 0.007 % prevalence.
        rare = [i for i in range(n_classes) if grand and totals[i] / grand < 0.02]
        print("\nabsolute voxel counts for the rare classes (0 = class absent from that log):")
        header = "  ".join(config.CLASS_NAMES[i][:13].rjust(13) for i in rare)
        print(f"  {'log':<14} {header}")
        for log in sorted(per_log):
            c = per_log[log]
            cells = "  ".join(f"{int(c[i]):>13,}" for i in rare)
            print(f"  {log:<14} {cells}")
        missing = {
            config.CLASS_NAMES[i]: sorted(l for l in per_log if per_log[l][i] == 0)
            for i in rare
        }
        for name, logs in missing.items():
            if logs:
                print(f"  -> {name} is absent from: {', '.join(logs)}")

    if args.yaml:
        vec = ", ".join(f"{totals[i] / grand:.6f}" for i in range(n_classes))
        print(f"\nclass_freqs: [{vec}]")
        cfg = list(config.CLASS_FREQS)
        if len(cfg) == n_classes:
            drift = max(abs(totals[i] / grand - cfg[i]) for i in range(n_classes))
            verdict = "matches" if drift < 5e-6 else f"DIFFERS by up to {drift:.6f}"
            print(f"# configs/dataset.yaml class_freqs {verdict}")


if __name__ == "__main__":
    main()
