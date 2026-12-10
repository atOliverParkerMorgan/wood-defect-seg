"""Phase 1 folds (nnU-Net splits_final.json) for a dataset of the 21 gold parts + the 31 logs.

  0-4   leave one gold log out (as Dataset012; not trained in phase 1)
  5     official: train the 31 logs, validate on the 21 gold parts            (1.6 label quality; scaling n = 31)
  6-10  cross-validation over the logs: 5 folds, validate on the held-out logs (1.4; the package's splits.json cv_logs)
  11-15 scaling: nested subsets of 4 and 8 logs (seeds 0 and 1) and 16 logs (seed 0), validate on the gold (1.5)

    python splits.py RAW_DATASET_DIR OUT.json
"""
import json
import random
import sys
from pathlib import Path

CV_SEED, CV_FOLDS = 20261121, 5           # the same folds as the v1.0 package's splits.json
SCALE = [(4, 0), (4, 1), (8, 0), (8, 1), (16, 0)]


def num(c):
    return int(c.split("_")[1])


def folds(cases):
    gold = sorted(c for c in cases if "_part" in c)
    logs = sorted((c for c in cases if "_part" not in c), key=num)
    by = {}
    for g in gold:
        by.setdefault(g.rsplit("_part", 1)[0], []).append(g)
    out = [{"train": sorted(c for c in cases if c not in by[g]), "val": sorted(by[g])} for g in sorted(by)]
    out.append({"train": logs, "val": gold})
    order = list(logs)
    random.Random(CV_SEED).shuffle(order)
    for k in range(CV_FOLDS):
        test = order[k::CV_FOLDS]
        out.append({"train": [c for c in logs if c not in test], "val": sorted(test, key=num)})
    for n, seed in SCALE:
        o = list(logs)
        random.Random(1000 + seed).shuffle(o)
        out.append({"train": sorted(o[:n], key=num), "val": gold})
    return out


if __name__ == "__main__":
    raw = Path(sys.argv[1])
    cases = sorted(p.name[: -len(".nii.gz")] for p in (raw / "labelsTr").glob("*.nii.gz"))
    f = folds(cases)
    Path(sys.argv[2]).write_text(json.dumps(f, indent=2))
    print(f"{len(f)} folds -> {sys.argv[2]}: " + ", ".join(f"{i}: {len(x['train'])} train / {len(x['val'])} val" for i, x in enumerate(f)))
