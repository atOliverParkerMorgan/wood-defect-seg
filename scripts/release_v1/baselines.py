"""Dataset v1.0, item 6: the baseline results for the README and the thesis (docs/NEXT_PHASE.md, 1.1).

    python baselines.py RESULTS_GOLD_DIR RESULTS_HAND_DIR OUT.md [FINAL_DIR]
        (results/bench/v10, results/bench/hand_v1, results/bench/phase1/Dataset016_WoodFinal_2026-12-02)

FINAL_DIR, when given, holds the phase-1 scores of the model trained on the released labels (scripts/release_v1/phase1
score.sh: official_gold.json / official_hand.json, and official_nostem_* without the test log dub_1's stem-mates);
they are added as arms, with the paired questions "labels of this release vs 2026-11-18" and "stem-mates left out".

The official split's arms (Dataset012 fold 5: train on the 31 logs, test on the 21 gold parts): one table against
gold v9 (the benchmark's number) and one against the CVAT hand labels (read Knot, Rot and wood galleries there), then
the paired comparisons that answer the arms' questions. A difference is called an effect only when it is at least
CLAIM_MIN in mean Dice and has the same sign on at least CLAIM_LOGS of the 5 test logs (the run-to-run noise measured
here was 0.004; a two-sided test on 5 paired logs cannot go below p = 0.0625).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from wood_seg.evaluation import benchmark as bm

ARMS = {"d12_b05_pretrained_official": "b05 nnFoundationCNN fine-tune (300 ep)",
        "d12_b05c_scratch_official": "b05c same network from scratch (1000 ep)",
        "d12_b01_resenc_wood_official": "b01 ResEnc-L + wood recipe (1000 ep)",
        "d12_b02_resenc_vanilla_official": "b02 ResEnc-L, plain nnU-Net (1000 ep)",
        "d11_e02_baseline": "earlier: student on 2026-09 pseudo-labels (5 folds)",
        "d2_e02_baseline": "earlier: teacher on the gold only (5 folds)",
        "final": "**baseline: b05 recipe on the benchmark labels (2026-12-02)**",
        "final_nostem": "baseline without DUB_10/DUB_19 (stem-mates of the test log dub_1)"}
FINAL_FILES = {"final": "official", "final_nostem": "official_nostem"}
QUESTIONS = [("d12_b05c_scratch_official", "d12_b05_pretrained_official", "pretraining (b05 - b05c)"),
             ("d12_b02_resenc_vanilla_official", "d12_b05c_scratch_official", "192³ patch + z-score vs 224×128×224 + CT norm (b05c - b02)"),
             ("d12_b02_resenc_vanilla_official", "d12_b01_resenc_wood_official", "the wood recipe (b01 - b02)"),
             ("d2_e02_baseline", "d12_b02_resenc_vanilla_official", "training on the 31 labelled logs vs on the 4 other gold logs (b02 - teacher)"),
             ("d11_e02_baseline", "d12_b05_pretrained_official", "new labels + pretraining vs the earlier student (b05 - d11)"),
             ("d12_b05_pretrained_official", "final", "benchmark labels (2026-12-02) vs those of 2026-11-18, same recipe (baseline - b05)"),
             ("final", "final_nostem", "without the test log's stem-mates DUB_10/DUB_19 (fold 6 - fold 5)")]
CLAIM_MIN, CLAIM_LOGS = 0.01, 4


def load(d: Path, final: Path = None, ref: str = "gold") -> dict:
    out = {p.stem: json.loads(p.read_text()) for p in sorted(Path(d).glob("*.json")) if p.stem in ARMS}
    if final is not None:
        for k, stem in FINAL_FILES.items():
            p = Path(final) / f"{stem}_{ref}.json"
            if p.exists():
                out[k] = json.loads(p.read_text())
    for r in out.values():               # summaries with the current scoring code (the interval changed 2026-12-11)
        if "cases" in r:
            r["summary"] = bm.summarize(r["cases"])
    return out


def verdict(p: dict) -> str:
    m = p["mean_1_6"]
    if not math.isfinite(m["mean"]):
        return "–"
    n = len(m["diff"])
    same = m["better"] if m["mean"] > 0 else m["worse"]
    if abs(m["mean"]) >= CLAIM_MIN and same >= min(CLAIM_LOGS, n):
        return "effect" + (" (better)" if m["mean"] > 0 else " (worse)")
    return "no claimable difference"


def section(title: str, res: dict, note: str) -> list:
    if not res:
        return [f"### {title}", "", "_not scored yet_", ""]
    names = {ARMS[k]: v for k, v in res.items()}
    out = [f"### {title}", "", note, "", bm.table(names), ""]
    rows = ["| question | mean difference [paired 95 % CI] | logs better/worse | verdict |", "|---|---|---|---|"]
    for a, b, q in QUESTIONS:
        if a in res and b in res:
            p = bm.paired(res[a], res[b])
            m = p["mean_1_6"]
            rows.append(f"| {q} | {m['mean']:+.3f} [{m['ci95'][0]:+.3f}, {m['ci95'][1]:+.3f}] | {m['better']}/{m['worse']} | {verdict(p)} |")
    if len(rows) > 2:
        out += rows + [""]
    return out


def main():
    gold, hand, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    final = Path(sys.argv[4]) if len(sys.argv) > 4 and Path(sys.argv[4]).is_dir() else None
    g, h = load(gold, final, "gold"), load(hand, final, "hand")
    lines = ["## Baselines", "",
             f"Official split (train on the 31 logs, test on the 21 gold parts of 5 logs). Dice per class over the logs "
             f"that have it, mean over classes 1-6 with a bootstrap interval over the 5 logs. An effect needs at least "
             f"{CLAIM_MIN} mean Dice and the same sign on {CLAIM_LOGS} of 5 logs. b01-b05c were trained on the labels "
             f"of 2026-11-18; the baseline on the benchmark labels (`labels_benchmark.nii.gz`). The earlier models were trained on older labels "
             f"and gold logs (5-fold, held-out parts), so they are references, not arms.", ""]
    tag = gold.name.replace("labels_final_", "")
    lines += section(f"Against gold {tag}", g, "Bark, healthy wood and crack width partly follow the labelling rules here.")
    lines += section("Against the hand labels (CVAT)", h, "Knot, rot and the galleries in the wood are the independent "
                     "check here; bark (inner edge) and crack width follow other conventions in the hand labels.")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
