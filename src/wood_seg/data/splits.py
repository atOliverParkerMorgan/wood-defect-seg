"""Write a leave-one-log-out ``splits_final.json`` that never leaks a log across folds.

All ``<log>_partN`` sub-volumes are grouped by their source log; each fold holds one
log out for validation and trains on the rest. With one log per fold this is exact
leave-one-log-out cross-validation.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, List, Optional, Union

PathLike = Union[str, Path]


def log_of(case_id: str) -> str:
    """The log a case comes from: ``dub_1_part3`` -> ``dub_1``; a whole log is its own log."""
    return case_id.rsplit("_part", 1)[0] if "_part" in case_id else case_id


_source_log = log_of   # the older name


def build_splits(case_ids: Iterable[str]) -> List[dict]:
    groups = defaultdict(list)
    for cid in case_ids:
        groups[_source_log(cid)].append(cid)

    log_names = sorted(groups)
    for g in log_names:
        groups[g] = sorted(groups[g])

    splits = []
    for val_log in log_names:
        val = groups[val_log]
        train = sorted(c for g in log_names if g != val_log for c in groups[g])
        splits.append({"train": train, "val": val})
    return splits


def discover_case_ids(preprocessed_dataset_dir: Path) -> List[str]:
    ids = set()
    for f in preprocessed_dataset_dir.glob("*.npz"):
        ids.add(f.stem)
    if not ids:
        # fall back to gt_segmentations if preprocessing hasn't produced .npz yet
        gt = preprocessed_dataset_dir / "gt_segmentations"
        if gt.is_dir():
            for f in gt.glob("*.nii.gz"):
                ids.add(f.name[: -len(".nii.gz")])
    return sorted(ids)


def write_leave_one_log_out_splits(
    preprocessed_dataset_dir: PathLike,
    output: Optional[PathLike] = None,
) -> Path:
    preprocessed_dataset_dir = Path(preprocessed_dataset_dir)
    case_ids = discover_case_ids(preprocessed_dataset_dir)
    if not case_ids:
        raise FileNotFoundError(
            f"No preprocessed cases found under {preprocessed_dataset_dir}. "
            "Run planning/preprocessing first."
        )
    splits = build_splits(case_ids)
    out_path = Path(output) if output else preprocessed_dataset_dir / "splits_final.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=4)
    # ASCII arrow on purpose: this goes to stdout, and a Windows console under cp1252
    # raises UnicodeEncodeError on U+2192, which fails the run rather than the print.
    print(f"[splits] wrote {len(splits)} fold(s) -> {out_path}")
    return out_path


def build_benchmark_splits(case_ids: Iterable[str]) -> List[dict]:
    """The benchmark folds over gold parts (``<log>_partN``) and whole logs (pseudo- or procedure-labelled):

    - folds 0..k-1: leave one gold log out; its parts are the validation set and every other case, all whole logs
      included, trains (the self-training folds 31-35 of Dataset011, without the circular whole-log folds);
    - fold k (the official benchmark split): train on the whole logs only, validate on every gold part.
    """
    ids = sorted(case_ids)
    gold = [c for c in ids if "_part" in c]
    logs = [c for c in ids if "_part" not in c]
    if not gold:
        raise ValueError("no gold parts (<log>_partN) among the cases")
    groups = defaultdict(list)
    for c in gold:
        groups[_source_log(c)].append(c)
    splits = []
    for g in sorted(groups):
        val = sorted(groups[g])
        splits.append({"train": sorted(c for c in ids if c not in val), "val": val})
    splits.append({"train": logs, "val": gold})
    return splits


def write_benchmark_splits(preprocessed_dataset_dir: PathLike, output: Optional[PathLike] = None) -> Path:
    preprocessed_dataset_dir = Path(preprocessed_dataset_dir)
    case_ids = discover_case_ids(preprocessed_dataset_dir)
    if not case_ids:
        raise FileNotFoundError(f"No preprocessed cases found under {preprocessed_dataset_dir}.")
    splits = build_benchmark_splits(case_ids)
    out_path = Path(output) if output else preprocessed_dataset_dir / "splits_final.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=4)
    print(f"[splits] wrote {len(splits)} benchmark fold(s) -> {out_path} "
          f"(0-{len(splits) - 2}: leave one gold log out; {len(splits) - 1}: train logs, test all gold)")
    return out_path
