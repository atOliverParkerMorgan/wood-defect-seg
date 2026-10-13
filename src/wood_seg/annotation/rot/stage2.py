"""GPU stage 2: re-predict the 31 logs without the rot→crack rule, so the Q3 convention applies there.

Each log is predicted again by both voters exactly as its stored voter was made (the same 5-fold
ensemble, and the same longitudinal chunks where the original run needed them), with no
postprocessing. The raw labelmap goes to ``<out>/<d2|d11>/<case>.nii.gz``; the stored voters are
never touched. ``check`` postprocesses the raw labelmap with the old rules and compares it with the
stored voter: they should agree almost everywhere, which shows the raw labelmap is the stored one
before its rules.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from wood_seg.annotation import volumes

OUT = Path("data/annotation/rot_stage2")
FOLDS = {"d2": "0 1 2 3 4", "d11": "31 32 33 34 35"}
# Logs the original pseudo-label runs predicted in 2 chunks (Slurm arrays 12279 and 12401).
CHUNKED = {
    "d2": {"DUB_12", "DUB_14", "DUB_18", "DUB_20", "DUB_23", "DUB_24", "DUB_25", "DUB_28", "DUB_31", "DUB_36"},
    "d11": {"DUB_12", "DUB_14", "DUB_16", "DUB_17", "DUB_18", "DUB_19", "DUB_20", "DUB_23", "DUB_24", "DUB_25",
            "DUB_28", "DUB_31", "DUB_36"},
}
OVERLAP = 20
MIN_AGREE = 0.999


def jobs(cases_root: Path, pair: List[str]) -> List[Tuple[str, int, str]]:
    """(spec, voter position, case) for every log and voter, voter-major: index = voter * n_logs + log."""
    cases = sorted(d.name for d in Path(cases_root).iterdir() if (d / "meta.json").exists())
    return [(spec, i, c) for i, spec in enumerate(pair) for c in cases]


def raw_path(out_root: Path, spec: str, case: str) -> Path:
    return Path(out_root) / spec.split(":")[0] / f"{case}.nii.gz"


def run(spec: str, case: str, ct: Path, out_root: Path = OUT) -> Path:
    """Predict *case* with *spec*'s ensemble, no rules; return the raw labelmap. Skips a finished one."""
    from wood_seg.cli import _apply_experiment, _prep_env

    final = raw_path(out_root, spec, case)
    if final.exists():
        print(f"[rot-stage2] {spec} {case}: already predicted", flush=True)
        return final
    ds, exp = spec.split(":", 1)
    _prep_env()
    trainer = _apply_experiment(exp)
    work = final.parent / f"_work_{case}"
    shutil.rmtree(work, ignore_errors=True)
    kw = dict(fold=FOLDS[ds], trainer=trainer, do_postprocess=False, export_slicer=False,
              num_preprocess_workers=1, num_export_workers=1, dataset_id=int(ds.lstrip("d")))
    if case in CHUNKED[ds]:
        from wood_seg.inference.chunked_predict import predict_log_chunked

        res = predict_log_chunked(ct, work, n_splits=2, overlap=OVERLAP, **kw)
    else:
        from wood_seg.inference.predict import predict_log

        res = predict_log(ct, work, **kw)
    tmp = final.with_name(final.name + ".part")
    shutil.copyfile(res["labelmap"], tmp)
    os.replace(tmp, final)
    shutil.rmtree(work, ignore_errors=True)
    print(f"[rot-stage2] {spec} {case}: -> {final}", flush=True)
    return final


def check(raw: Path, stored: Path) -> Dict[str, object]:
    """The raw labelmap after the old rules against the stored voter, and what Q3 changes."""
    from wood_seg.postprocessing.rules import postprocess

    r = volumes.load(raw, np.uint8).data
    s = volumes.load(stored, np.uint8).data
    if r.shape != s.shape:
        return {"ok": False, "reason": f"shape {r.shape} != stored {s.shape}"}
    old = postprocess(r)[0]
    agree = float((old == s).mean())
    new, stats = postprocess(r, rot_convention="enclosed")
    changed = old != new
    out = {"agree_with_stored": round(agree, 6), "ok": agree >= MIN_AGREE,
           "q3_changed_voxels": int(changed.sum()),
           "q3_crack_to_rot_voxels": int((changed & (old == volumes.LABEL_CRACK) & (new == volumes.LABEL_ROT)).sum()),
           "rot_voxels": {"stored": int((s == volumes.LABEL_ROT).sum()), "enclosed": int((new == volumes.LABEL_ROT).sum())},
           "crack_to_rot_components": stats.get("crack_to_rot")}
    if not out["ok"]:
        out["reason"] = f"only {agree:.4%} of voxels match the stored voter"
    return out


def finish(case_dir: Path, pair: List[str], out_root: Path = OUT) -> Dict[str, object]:
    """Check both raw labelmaps of a log; when both match their stored voters, record them as
    ``raw_voters`` in the log's meta.json (written atomically: other steps read it)."""
    meta_p = Path(case_dir) / "meta.json"
    meta = json.loads(meta_p.read_text())
    case = meta["case"]
    raws = [raw_path(out_root, spec, case) for spec in pair]
    rep: Dict[str, object] = {"case": case}
    if not all(p.exists() for p in raws):
        rep.update(ok=False, reason="missing " + ", ".join(str(p) for p in raws if not p.exists()))
        return rep
    rep["voters"] = {spec: check(p, Path(s)) for spec, p, s in zip(pair, raws, meta["voters"])}
    rep["ok"] = all(v["ok"] for v in rep["voters"].values())
    (raws[0].parent.parent / f"{case}.check.json").write_text(json.dumps(rep, indent=1))
    if rep["ok"]:
        meta["raw_voters"] = [str(p) for p in raws]
        tmp = meta_p.with_name("meta.json.part")
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, meta_p)
    return rep
