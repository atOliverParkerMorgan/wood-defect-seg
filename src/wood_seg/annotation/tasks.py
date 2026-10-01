"""Default decision for every component, and which components go to a reviewer."""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from wood_seg.annotation.volumes import REVIEW_CLASSES


def _priority(p: float, rec: dict) -> float:
    uncertainty = 1.0 - 2.0 * abs(p - 0.5)
    return uncertainty * math.log1p(rec["vol_mm3"])


def select(
    records: Sequence[dict],
    probs: Optional[Dict[str, float]],
    lo: float = 0.15,
    hi: float = 0.85,
    min_vol_mm3: float = 1.0,
    audit_rate: float = 0.03,
    audit_min: int = 3,
    max_per_class: int = 80,
    seed: int = 0,
    policy: Optional[Dict[int, bool]] = None,
    review_classes: Optional[Sequence[int]] = None,
) -> Tuple[List[dict], Dict[str, dict], dict]:
    """Return (tasks, defaults, summary).

    Every component gets a default: the bark shell is kept, specks under *min_vol_mm3* are
    deleted, and the rest follow the filter, or the majority vote for classes where *policy*
    says the filter did not beat it (or when there is no filter at all).
    Components without a confident decision are queued, largest and most uncertain first,
    up to *max_per_class* per class; a small random audit of confident ones is queued too,
    so the error rate of the automatic decisions can be measured rather than assumed.

    Classes outside *review_classes* keep their defaults and only contribute audit items: on
    the annotated logs, reviewing them changed Dice by under 0.015.
    """
    rng = random.Random(seed)
    defaults: Dict[str, dict] = {}
    uncertain = {c: [] for c in REVIEW_CLASSES}
    confident = {c: [] for c in REVIEW_CLASSES}
    for r in records:
        if r.get("is_main"):
            defaults[r["id"]] = {"decision": "keep", "source": "bark-shell"}
            continue
        if r["vol_mm3"] < min_vol_mm3:
            defaults[r["id"]] = {"decision": "delete", "source": "too-small"}
            continue
        p = probs.get(r["id"]) if probs else None
        if p is None or (policy is not None and not policy.get(r["cls"], True)):
            keep = r["core_frac"] > 0
            defaults[r["id"]] = {"decision": "keep" if keep else "delete", "source": "majority"}
            if p is not None:
                defaults[r["id"]]["p_keep"] = p
            uncertain[r["cls"]].append((0.5, r))
            continue
        defaults[r["id"]] = {"decision": "keep" if p >= 0.5 else "delete", "source": "filter",
                             "p_keep": p}
        (confident if (p <= lo or p >= hi) else uncertain)[r["cls"]].append((p, r))

    tasks: List[dict] = []
    summary = {"components": len(records), "per_class": {}}
    reviewed = set(REVIEW_CLASSES if review_classes is None else review_classes)
    for c in REVIEW_CLASSES:
        ranked = sorted(uncertain[c], key=lambda pr: -_priority(pr[0], pr[1]))
        if c in reviewed:
            chosen = ranked[:max_per_class]
            pool = confident[c]
        else:
            chosen = []
            pool = confident[c] + uncertain[c]
        n_audit = min(len(pool), max(audit_min, round(audit_rate * len(pool)))) if pool else 0
        audit = rng.sample(pool, n_audit) if n_audit else []
        for why, group in (("uncertain", chosen), ("audit", audit)):
            for p, r in group:
                shown = defaults[r["id"]].get("p_keep", p)
                tasks.append(make_task(r, shown, defaults[r["id"]]["decision"], why))
        summary["per_class"][str(c)] = {
            "uncertain": len(ranked), "queued_uncertain": len(chosen),
            "confident": len(pool), "audited": len(audit),
        }
    return tasks, defaults, summary


def make_task(r: dict, p: float, default: str, why: str) -> dict:
    t = {k: r[k] for k in ("id", "case", "cls", "cls_name", "k", "vol_mm3", "along_log_mm",
                           "cross_mm", "r_norm")}
    t.update(p_keep=p, default=default, why=why)
    if "target" in r:
        t["target"] = r["target"]
    return t
