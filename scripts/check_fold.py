"""Refuse to train a fold that ``splits_final.json`` does not define.

nnU-Net's fallback for a missing fold is silent: it prints ``This random 80:20 split has N
training and M validation cases`` and trains on a fresh random split over every case. That
is a different protocol, and a run produced that way is not comparable to the folds around
it. In the July 2026 sweeps it manufactured a sixth "fold" whose score was then reported as
the low end of the fold range.

Also verifies the split is genuine leave-one-log-out, since ``build_splits`` guarantees that
but nnU-Net's own random split does not, and whichever file happens to be on disk wins.

Usage:
    python scripts/check_fold.py --dataset-id 2 --fold 3
    python scripts/check_fold.py --dataset-id 2            # audit every fold, no fold check
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wood_seg.env import nnunet_dirs


def _source_log(case_id: str) -> str:
    return case_id.rsplit("_part", 1)[0] if "_part" in case_id else case_id


def _find_splits(dataset_id: int) -> Path:
    base = nnunet_dirs()["nnUNet_preprocessed"]
    matches = sorted(base.glob(f"Dataset{dataset_id:03d}_*"))
    if not matches:
        sys.exit(f"[check-fold] no preprocessed Dataset{dataset_id:03d}_* under {base}")
    path = matches[0] / "splits_final.json"
    if not path.is_file():
        sys.exit(f"[check-fold] no splits_final.json at {path} — run `wood-seg gen-splits`")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-id", type=int, required=True)
    ap.add_argument("--fold", type=int, default=None)
    args = ap.parse_args()

    path = _find_splits(args.dataset_id)
    splits = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(splits, list) or not splits:
        sys.exit(f"[check-fold] {path} is not a non-empty list of folds")

    print(f"[check-fold] {path}: {len(splits)} fold(s)")
    leaks = []
    for i, fold in enumerate(splits):
        val_logs = sorted({_source_log(c) for c in fold.get("val", [])})
        train_logs = sorted({_source_log(c) for c in fold.get("train", [])})
        shared = sorted(set(val_logs) & set(train_logs))
        flag = ""
        if shared:
            leaks.append((i, shared))
            flag = f"  <-- LEAK: {', '.join(shared)} on both sides"
        elif len(val_logs) != 1:
            flag = f"  <-- not leave-one-log-out: {len(val_logs)} logs held out"
        print(
            f"  fold {i}: {len(fold.get('train', []))} train / {len(fold.get('val', []))} val"
            f" | val log(s) {val_logs}{flag}"
        )

    if leaks:
        print(
            "[check-fold] WARNING: a log appears in both train and val. Sub-volumes are cut "
            "with a 10-slice margin on each side, so adjacent sections share 20 slices and "
            "the validation score is optimistic. Regenerate with `wood-seg gen-splits`.",
            file=sys.stderr,
        )

    if args.fold is not None:
        if not 0 <= args.fold < len(splits):
            sys.exit(
                f"[check-fold] fold {args.fold} does not exist: the split file defines "
                f"{len(splits)} fold(s) (0-{len(splits) - 1}). Training it would silently "
                "fall back to nnU-Net's random 80:20 split. Fix the --array bound."
            )
        print(f"[check-fold] fold {args.fold} OK")


if __name__ == "__main__":
    main()
