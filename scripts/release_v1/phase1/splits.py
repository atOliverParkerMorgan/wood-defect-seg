"""Phase 1 folds (nnU-Net splits_final.json) for a dataset of the 21 gold parts + the 31 logs.

nnUNetv2_train_pretrained takes folds 0-9 only, so the folds come in two layouts of at most 10, one per dataset id
(the second dataset is a symlink alias of the first: alias.sh):

  bench  (the dataset itself)
    0-4  leave one gold log out (train the 31 logs and the other gold logs)
    5    official: train the 31 logs, validate on the 21 gold parts                    (the package's "official")
    6    official without stem leaks: as 5, minus the logs cut from a gold log's stem (DUB_10, DUB_19 share S6
         with dub_1); report fold 5 and fold 6 side by side
  cvscale  (the alias)
    0-4  cross-validation over the logs grouped by stem: the package's cv_stems, validate on the held-out logs
    5-9  scaling: nested subsets of 4 and 8 logs (seeds 0 and 1) and 16 logs (seed 0), validate on the gold; each
         subset takes logs from as many stems as it can (one per stem first), so 4 logs are not 4 sections of one tree

Until 2026-12-11 one 16-fold file used random log-level folds (the package's cv_logs): 16 of the 31 held-out logs
had a section of their stem in training. Results from those folds are optimistic; do not mix them with these.

    python splits.py RAW_DATASET_DIR OUT.json [--layout bench|cvscale] [--stems configs/stems.json]
"""
import argparse
import importlib.util
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCALE = [(4, 0), (4, 1), (8, 0), (8, 1), (16, 0)]
N_LOGS, N_PARTS, N_GOLD_LOGS = 31, 21, 5


def _package():
    spec = importlib.util.spec_from_file_location("package_v1", HERE.parent / "package.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def num(c):
    return int(c.split("_")[1])


def gold_of(part):
    return part.rsplit("_part", 1)[0]


def stem_map(stems: dict) -> dict:
    return {c: s for s, cs in stems["stems"].items() for c in cs}


def scale_order(logs: list, stems: dict, seed: int) -> list:
    """The logs in the order the nested subsets take them: shuffle the stems, then go round them taking one log of
    each per turn (singles are stems of one), so the first n logs come from as many trees as possible."""
    sm = stem_map(stems)
    groups = {}
    for c in logs:
        groups.setdefault(sm.get(c, c), []).append(c)
    rng = random.Random(1000 + seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(groups[k])
    order, turn = [], 0
    while len(order) < len(logs):
        for k in keys:
            if turn < len(groups[k]):
                order.append(groups[k][turn])
        turn += 1
    return order


def folds(cases: list, stems: dict, layout: str = "bench", strict: bool = True) -> list:
    gold = sorted(c for c in cases if "_part" in c)
    logs = sorted((c for c in cases if "_part" not in c), key=num)
    by = {}
    for g in gold:
        by.setdefault(gold_of(g), []).append(g)
    if strict and (len(logs), len(gold), len(by)) != (N_LOGS, N_PARTS, N_GOLD_LOGS):
        raise SystemExit(f"expected {N_LOGS} logs, {N_PARTS} gold parts of {N_GOLD_LOGS} logs; found {len(logs)}, "
                         f"{len(gold)} of {len(by)}: the fold numbers would shift (check GOLD and RELEASE)")
    out = []
    if layout == "bench":
        out += [{"train": sorted(c for c in cases if c not in by[g]), "val": sorted(by[g])} for g in sorted(by)]
        out.append({"train": logs, "val": gold})
        sm = stem_map(stems)
        gold_stems = {sm[g] for g in by if g in sm}
        mates = {c for c in logs if sm.get(c) in gold_stems}
        out.append({"train": [c for c in logs if c not in mates], "val": gold})
    elif layout == "cvscale":
        for f in _package().stem_folds(logs, stems):
            out.append({"train": f["train"], "val": f["test"]})
        orders = {seed: scale_order(logs, stems, seed) for seed in {s for _, s in SCALE}}
        for n, seed in SCALE:
            out.append({"train": sorted(orders[seed][:n], key=num), "val": gold})
    else:
        raise SystemExit(f"unknown layout {layout}")
    assert len(out) <= 10, "nnUNetv2_train_pretrained takes folds 0-9 only"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("raw", type=Path, help="the nnU-Net raw dataset folder (labelsTr/)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--layout", default="bench", choices=["bench", "cvscale"])
    ap.add_argument("--stems", type=Path, default=ROOT / "configs" / "stems.json")
    a = ap.parse_args()
    cases = sorted(p.name[: -len(".nii.gz")] for p in (a.raw / "labelsTr").glob("*.nii.gz"))
    f = folds(cases, json.loads(a.stems.read_text()), a.layout)
    a.out.write_text(json.dumps(f, indent=2))
    print(f"{a.layout}: {len(f)} folds -> {a.out}: " +
          ", ".join(f"{i}: {len(x['train'])} train / {len(x['val'])} val" for i, x in enumerate(f)))


if __name__ == "__main__":
    main()
