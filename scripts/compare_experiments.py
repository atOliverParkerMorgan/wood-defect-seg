"""Compare experiments against a baseline on paired per-fold scores.

Reads the CSV that ``collect_results.py --folds N --csv`` writes and, for each experiment,
compares its per-fold Dice against the baseline's on the folds BOTH completed. Reports the
paired mean difference, a bootstrap confidence interval over folds, and a Wilcoxon
signed-rank p-value.

Two properties of this design are stated in the output rather than left for a reader to
work out, because both change how the numbers should be read:

* A two-sided Wilcoxon signed-rank test on n paired folds cannot return a p-value below
  2^-(n-1) at n<=6: with 5 folds the floor is 0.0625, so p<0.05 is unreachable no matter how
  large the effect. The test can therefore never license a claim of significance here. It is
  reported for the effect direction and consistency, not as a gate.
* Configurations that completed different fold sets are compared only on their intersection.
  On the July 2026 sweeps e06 and e07 sat 0.0014 apart on fold 0 and 0.035 apart once the
  four shared folds were averaged, so the intersection matters.

Usage:
    poetry run python scripts/collect_results.py --folds 5 --csv campaign.csv
    poetry run python scripts/compare_experiments.py campaign.csv --baseline e02_baseline
    poetry run python scripts/compare_experiments.py campaign.csv --noise-floor e02b_baseline_repeat
"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
import statistics
from pathlib import Path


def _read(path: Path) -> dict[str, dict[int, float]]:
    per_exp: dict[str, dict[int, float]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            exp = (row.get("experiment") or "").strip()
            if not exp:
                continue
            folds: dict[int, float] = {}
            for key, val in row.items():
                if key and key.startswith("fold") and key[4:].isdigit() and val not in (None, ""):
                    try:
                        folds[int(key[4:])] = float(val)
                    except ValueError:
                        pass
            if folds:
                per_exp[exp] = folds
    return per_exp


def _wilcoxon_exact(diffs: list[float]) -> tuple[float, float]:
    """Exact two-sided signed-rank p-value. Zeros dropped, ties get average ranks."""
    nz = [d for d in diffs if d != 0.0]
    n = len(nz)
    if n == 0:
        return float("nan"), float("nan")
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(nz[order[j + 1]]) == abs(nz[order[i]]):
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    w_pos = sum(r for r, d in zip(ranks, nz) if d > 0)
    w = min(w_pos, sum(ranks) - w_pos)

    # Enumerate every sign assignment: exact, and n is tiny here.
    total = 0
    hits = 0
    for signs in itertools.product((0, 1), repeat=n):
        s = sum(r for r, keep in zip(ranks, signs) if keep)
        total += 1
        if min(s, sum(ranks) - s) <= w:
            hits += 1
    return w, hits / total


def _bootstrap_ci(diffs: list[float], n_boot: int = 20000, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI over folds. Deterministic: enumerates when the space is small."""
    n = len(diffs)
    if n == 0:
        return float("nan"), float("nan")
    if n ** n <= n_boot:  # n<=5 -> at most 3125 resamples, so do all of them
        means = [statistics.fmean(c) for c in itertools.product(diffs, repeat=n)]
    else:
        import random

        rng = random.Random(0)
        means = [statistics.fmean(rng.choices(diffs, k=n)) for _ in range(n_boot)]
    means.sort()
    lo = means[max(0, int(math.floor(alpha / 2 * len(means))))]
    hi = means[min(len(means) - 1, int(math.ceil((1 - alpha / 2) * len(means))) - 1)]
    return lo, hi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--baseline", default="e02_baseline")
    ap.add_argument("--noise-floor", default="e02b_baseline_repeat",
                    help="A plain repeat of the baseline; its per-fold gap is the noise floor.")
    args = ap.parse_args()

    per_exp = _read(args.csv)
    if args.baseline not in per_exp:
        raise SystemExit(f"baseline {args.baseline!r} not in {args.csv} "
                         f"(have: {', '.join(sorted(per_exp))})")
    base = per_exp[args.baseline]

    floor = None
    if args.noise_floor in per_exp:
        shared = sorted(set(base) & set(per_exp[args.noise_floor]))
        if shared:
            gaps = [abs(per_exp[args.noise_floor][f] - base[f]) for f in shared]
            floor = statistics.fmean(gaps)
            print(f"Run-to-run noise floor from {args.noise_floor} over folds {shared}:")
            print(f"  mean |difference| = {floor:.4f}   max = {max(gaps):.4f}\n")
    else:
        print(f"(no {args.noise_floor!r} in the CSV, so no measured noise floor)\n")

    n_base = len(base)
    if n_base <= 6:
        p_floor = 2.0 ** -(n_base - 1)
        print(f"With {n_base} paired folds the two-sided Wilcoxon p-value cannot go below "
              f"{p_floor:.4f}; p<0.05 is unreachable. Read p for direction, not significance.\n")

    hdr = f"{'experiment':<26} {'n':>2} {'mean diff':>10} {'95% CI':>19} {'p':>7}  verdict"
    print(hdr)
    print("-" * len(hdr))
    for exp in sorted(per_exp):
        if exp == args.baseline:
            continue
        shared = sorted(set(base) & set(per_exp[exp]))
        if not shared:
            print(f"{exp:<26} {'--':>2} {'no shared folds':>10}")
            continue
        diffs = [per_exp[exp][f] - base[f] for f in shared]
        md = statistics.fmean(diffs)
        lo, hi = _bootstrap_ci(diffs)
        _, p = _wilcoxon_exact(diffs)
        if floor is not None and abs(md) <= floor:
            verdict = "within noise floor"
        elif lo > 0:
            verdict = "consistently better"
        elif hi < 0:
            verdict = "consistently worse"
        else:
            verdict = "CI spans zero"
        print(f"{exp:<26} {len(shared):>2} {md:>+10.4f} [{lo:>+8.4f},{hi:>+8.4f}] {p:>7.4f}  {verdict}")

    print("\nFolds used per experiment:")
    for exp in sorted(per_exp):
        print(f"  {exp:<26} {sorted(per_exp[exp])}")


if __name__ == "__main__":
    main()
