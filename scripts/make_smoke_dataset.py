#!/usr/bin/env python3
"""Write a small synthetic 7-class dataset (for manual inspection / testing).

    python scripts/make_smoke_dataset.py --images data/raw/images --labels data/raw/labels --n 3
"""
from __future__ import annotations

import argparse

from wood_seg.smoke import make_synthetic_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    make_synthetic_dataset(args.images, args.labels, n_cases=args.n)


if __name__ == "__main__":
    main()
