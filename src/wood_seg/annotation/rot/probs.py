"""Re-predict the annotated parts with each model's held-out fold, keeping rot/knot/crack probabilities.

nnU-Net writes one ``<case>.npz`` of float probabilities per case (all classes, several GB for a part).
Only three channels are kept, as uint8 maps (probability × 255) beside the raw labelmap, in
``<out>/<d2|d11>/<case>_{rot,knot,crack}.nii.gz`` and ``<case>_raw.nii.gz``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from wood_seg.annotation import volumes

CHANNELS = {"rot": volumes.LABEL_ROT, "knot": 2, "crack": volumes.LABEL_CRACK}
MIN_MATCH = 0.99


def fold_jobs(pair: List[str]) -> List[Tuple[str, int]]:
    """(spec, fold) for every held-out fold of the two models: Dataset002 folds 0-4, Dataset011 folds 31-35."""
    out = []
    for spec in pair:
        ds = int(spec.split(":", 1)[0].lstrip("d"))
        out += [(spec, k if ds == 2 else 31 + k) for k in range(5)]
    return out


def held_out_cases(spec: str, fold: int) -> List[str]:
    from wood_seg.annotation.cli import _trainer_dir

    ds, exp = spec.split(":", 1)
    d = _trainer_dir(int(ds.lstrip("d")), exp) / f"fold_{fold}" / "validation"
    return sorted(p.name[: -len(".nii.gz")] for p in d.glob("*.nii.gz"))


def _orient(probs: np.ndarray, label: np.ndarray, seed: int = 0) -> np.ndarray:
    """*probs* (C, ...) as a view in *label*'s axis order: as stored, or with the spatial axes reversed
    (nnU-Net's readers return (z, y, x)). The order whose argmax matches the label wins."""
    rng = np.random.default_rng(seed)
    n = int(min(label.size, 2_000_000))
    idx = np.unravel_index(rng.choice(label.size, n, replace=False), label.shape)
    best, best_match = None, -1.0
    for cand in (probs, probs.transpose(0, *range(probs.ndim - 1, 0, -1))):
        if cand.shape[1:] != label.shape:
            continue
        match = float((cand[(slice(None),) + idx].argmax(axis=0) == label[idx]).mean())
        if match > best_match:
            best, best_match = cand, match
    if best is None or best_match < MIN_MATCH:
        raise ValueError(f"probabilities do not match the label (best argmax agreement {best_match:.3f})")
    return best


def probs_to_maps(npz_path: Path, label_path: Path, out_dir: Path, case: str) -> Dict[str, str]:
    """Write the uint8 rot/knot/crack maps and the raw label of one case; return their paths."""
    lab = volumes.load(label_path, np.uint8)
    with np.load(npz_path) as z:
        probs = z["probabilities"]
    p = _orient(probs, lab.data)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, c in CHANNELS.items():
        m = np.clip(np.rint(np.asarray(p[c], dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
        paths[name] = str(volumes.save_labels(out_dir / f"{case}_{name}.nii.gz", m, lab.affine))
    paths["raw"] = str(volumes.save_labels(out_dir / f"{case}_raw.nii.gz", lab.data, lab.affine))
    return paths


def run_fold(spec: str, fold: int, images: Path, out_root: Path, npp: int = 1, nps: int = 1) -> List[str]:
    """Predict the parts *fold* held out, with probabilities, and keep the three maps per part."""
    from wood_seg.cli import _apply_experiment, _prep_env
    from wood_seg.config import load_settings

    ds, exp = spec.split(":", 1)
    cases = held_out_cases(spec, fold)
    _prep_env()
    trainer = _apply_experiment(exp)
    s = load_settings().train
    tmp = Path(out_root) / f"_tmp_{ds}_f{fold}"
    in_dir, pred = tmp / "in", tmp / "pred"
    shutil.rmtree(tmp, ignore_errors=True)
    in_dir.mkdir(parents=True)
    for c in cases:
        os.symlink(Path(images).resolve() / f"{c}_0000.nii.gz", in_dir / f"{c}_0000.nii.gz")
    cmd = ["nnUNetv2_predict", "-i", str(in_dir), "-o", str(pred), "-d", ds.lstrip("d"), "-c", s.configuration,
           "-f", str(fold), "-tr", trainer, "-p", s.plans, "--save_probabilities", "-npp", str(npp), "-nps", str(nps)]
    print("[rot-probs] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=os.environ.copy())
    done = []
    for c in cases:
        probs_to_maps(pred / f"{c}.npz", pred / f"{c}.nii.gz", Path(out_root) / ds, c)
        (pred / f"{c}.npz").unlink()
        done.append(c)
        print(f"[rot-probs] {spec} fold {fold}: {c} done", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return done
