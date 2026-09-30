"""Real-vs-spurious component filter, trained on the annotated logs' held-out predictions."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from wood_seg import config
from wood_seg.annotation.volumes import REVIEW_CLASSES

NUMERIC = [
    "log_vol", "vote_mean", "vote_max_frac", "core_frac", "ct_norm", "ct_std_norm",
    "ct_contrast_norm", "along_log_mm", "cross_mm", "elongation", "fill", "r_norm",
    "shell_bg", "shell_wood", "shell_bark", "shell_defect",
]


def reviewable(rec: dict, min_vol_mm3: float) -> bool:
    return not rec.get("is_main") and rec["vol_mm3"] >= min_vol_mm3


def feature_row(rec: dict) -> List[float]:
    # Records read back from JSON carry None where they had NaN.
    row = [math.nan if rec.get(f) is None else float(rec[f]) for f in NUMERIC]
    row += [1.0 if rec["cls"] == c else 0.0 for c in REVIEW_CLASSES]
    return row


def _model():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10,
        l2_regularization=1.0, class_weight="balanced", random_state=0,
    )


def _log_of(case: str) -> str:
    return case.rsplit("_part", 1)[0] if "_part" in case else case


def _metrics(y: np.ndarray, p: np.ndarray, w: np.ndarray, base: np.ndarray, lo: float, hi: float) -> dict:
    from sklearn.metrics import roc_auc_score

    ok = np.isfinite(p)
    y, p, w, base = y[ok], p[ok], w[ok], base[ok]
    if y.size == 0:
        return {"n": 0}
    pred = p >= 0.5
    tp = int((pred & (y == 1)).sum())
    auto = (p <= lo) | (p >= hi)
    out = {
        "n": int(y.size),
        "real_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else math.nan,
        "accuracy": float((pred == (y == 1)).mean()),
        "precision": tp / max(int(pred.sum()), 1),
        "recall": tp / max(int((y == 1).sum()), 1),
        "voxel_weighted_accuracy": float((w * (pred == (y == 1))).sum() / max(w.sum(), 1)),
        "auto_fraction": float(auto.mean()),
        "auto_accuracy": float((pred[auto] == (y[auto] == 1)).mean()) if auto.any() else math.nan,
        "majority_vote_accuracy": float((base == (y == 1)).mean()),
    }
    return out


def train(records: Sequence[dict], min_vol_mm3: float = 1.0, lo: float = 0.15, hi: float = 0.85):
    """Leave-one-log-out evaluation, then a final model on everything.

    ``majority_vote_accuracy`` is the baseline of keeping exactly the components some voxels
    of which a majority of models agreed on; the filter has to beat it to be worth using.
    Returns (bundle, report, out_of_fold_probability_by_id).
    """
    rows = [r for r in records if reviewable(r, min_vol_mm3) and "y" in r]
    if not rows:
        raise ValueError("no labelled reviewable components")
    X = np.array([feature_row(r) for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows], dtype=int)
    w = np.array([r["n_vox"] for r in rows], dtype=float)
    base = np.array([r["core_frac"] > 0 for r in rows])
    groups = np.array([_log_of(r["case"]) for r in rows])
    oof = np.full(len(rows), math.nan)
    for g in sorted(set(groups.tolist())):
        te = groups == g
        tr = ~te
        if len(set(y[tr].tolist())) < 2:
            continue
        m = _model().fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]

    cls_arr = np.array([r["cls"] for r in rows])
    report: Dict[str, dict] = {"all": _metrics(y, oof, w, base, lo, hi)}
    for c in REVIEW_CLASSES:
        sel = cls_arr == c
        if sel.any():
            report[config.CLASS_NAMES[c]] = _metrics(y[sel], oof[sel], w[sel], base[sel], lo, hi)
    report["logs"] = sorted(set(groups.tolist()))
    policy = {c: use_filter_for(report.get(config.CLASS_NAMES[c], {})) for c in REVIEW_CLASSES}
    report["use_filter"] = {config.CLASS_NAMES[c]: v for c, v in policy.items()}

    bundle = {
        "model": _model().fit(X, y),
        "numeric": list(NUMERIC),
        "review_classes": list(REVIEW_CLASSES),
        "n_voters": int(rows[0]["n_voters"]),
        "min_vol_mm3": min_vol_mm3,
        "lo": lo,
        "hi": hi,
        "use_filter": policy,
    }
    return bundle, report, {r["id"]: float(p) for r, p in zip(rows, oof)}


def use_filter_for(m: dict, min_n: int = 30, min_auc: float = 0.65) -> bool:
    """Trust the filter for a class only where it beat the plain majority vote on held-out logs."""
    auc = m.get("auc", math.nan)
    return bool(m.get("n", 0) >= min_n and math.isfinite(auc) and auc >= min_auc
                and m["accuracy"] >= m["majority_vote_accuracy"])


def save(bundle: dict, path: Path) -> None:
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load(path: Path) -> dict:
    import joblib

    return joblib.load(path)


def predict(bundle: dict, records: Sequence[dict], n_voters: Optional[int] = None) -> Dict[str, float]:
    """Probability that each reviewable component is real."""
    if bundle["numeric"] != NUMERIC or bundle["review_classes"] != list(REVIEW_CLASSES):
        raise ValueError("filter was trained with a different feature set; retrain it")
    if n_voters is not None and n_voters != bundle["n_voters"]:
        raise ValueError(f"filter was trained with {bundle['n_voters']} voters, this case has "
                         f"{n_voters}; vote features would not be comparable")
    rows = [r for r in records if reviewable(r, bundle["min_vol_mm3"])]
    if not rows:
        return {}
    p = bundle["model"].predict_proba(np.array([feature_row(r) for r in rows], dtype=float))[:, 1]
    return {r["id"]: float(v) for r, v in zip(rows, p)}
