#!/bin/bash
# seg.nrrd of every log in ~/rv15/after (the current state) for the local Slicer copy of release 2026-12-18b
#SBATCH --job-name=v2-nrrd
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/morgaoli/v2/logs/%x_%j.log
set -euo pipefail
cd ~/wood-defect-seg; PY=$(~/.local/bin/poetry env info -p)/bin/python
mkdir -p ~/v2/nrrd_18b
PYTHONPATH=~/rv15/code/src "$PY" - <<'PYEOF'
import glob, os, numpy as np, nibabel as nib
from pathlib import Path
from wood_seg.inference.slicer import _write_seg_nrrd
for f in sorted(glob.glob(os.path.expanduser("~/rv15/after/DUB_*.nii.gz"))):
    c = os.path.basename(f)[:-7]; im = nib.load(f)
    _write_seg_nrrd(np.asarray(im.dataobj).astype(np.uint8), im.affine, Path(os.path.expanduser(f"~/v2/nrrd_18b/{c}.seg.nrrd")))
    print(c, flush=True)
PYEOF
echo done
