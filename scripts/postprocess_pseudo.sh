#!/bin/bash
# CPU Slurm ARRAY job: (re-)apply the full rule-based postprocessing pipeline
# (including the largest-wood-component rule) to every pseudo-labeled case, one case
# per array task -- same reasoning as submit_pseudo_array.sh: postprocessing a
# full-size CT volume is expensive enough (connected-component labeling + repeated
# morphological dilation over the whole array, several times) that a single
# sequential job processing ~30 cases risks the same walltime problem regardless of
# per-case speed, and each task now gets its own fresh time budget instead of sharing
# one job's clock.
#
# Updates all three copies that must stay in sync for each case:
#   data/pseudo/<case>/<case>.nii.gz          -- per-case labelmap (used by Slicer)
#   data/pseudo/<case>/<case>.seg.nrrd         -- regenerated from the corrected label
#   data/pseudo/labels/<case>.nii.gz           -- flat staging copy (used by self-training prep)
#
# Safe to re-run: postprocessing is deterministic, and data/pseudo/ only ever holds raw
# model predictions -- hand corrections made in Slicer are promoted to data/raw/, not
# written back here, so this never clobbers manual edits. Cases already reflecting the
# current rules just get reprocessed to the same result (a little wasted time, no harm).
#
# Usage (from the repo root):
#   N=$(poetry run python -c "from pathlib import Path; print(len(list(Path('data/pseudo').glob('DUB_*'))))")
#   sbatch --array=0-$((N-1))%4 scripts/postprocess_pseudo.sh
#SBATCH --job-name=postprocess-pseudo
#SBATCH --partition=cpu
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/%x_%A_%a.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs

echo "== postprocess array task $SLURM_ARRAY_TASK_ID on $(hostname) =="

poetry run python -u -c "
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

from wood_seg.postprocessing.rules import postprocess
from wood_seg.inference.slicer import to_slicer

index = int('$SLURM_ARRAY_TASK_ID')
pseudo_root = Path('data/pseudo')
labels_dir = pseudo_root / 'labels'
labels_dir.mkdir(parents=True, exist_ok=True)

cases = sorted(p for p in pseudo_root.glob('DUB_*') if p.is_dir())
if not (0 <= index < len(cases)):
    print(f'index {index} out of range (0-{len(cases) - 1})', flush=True)
    sys.exit(1)
case_dir = cases[index]
case = case_dir.name

labelmap = case_dir / f'{case}.nii.gz'
ct = case_dir / '_input' / f'{case}_0000.nii.gz'
if not labelmap.exists() or not ct.exists():
    print(f'{case}: SKIP, missing labelmap or ct', flush=True)
    sys.exit(0)

nii = nib.load(str(labelmap))
arr = np.asarray(nii.dataobj).astype(np.uint8)
cleaned, stats = postprocess(arr)
nib.save(nib.Nifti1Image(cleaned.astype(np.uint8), nii.affine, nii.header), str(labelmap))
print(f'{case}: postprocessed, {stats}', flush=True)

to_slicer(labelmap, case_dir / f'{case}.seg.nrrd', ct_path=ct)
shutil.copyfile(labelmap, labels_dir / f'{case}.nii.gz')
print(f'{case}: done', flush=True)
"
echo "== array task $SLURM_ARRAY_TASK_ID done =="
