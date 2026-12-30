#!/bin/bash
# DUB_*.seg.nrrd of $STATE (default ~/r13/after) for the local Slicer copy, six logs at a time -> ~/r13/nrrd
#SBATCH --job-name=r13-nrrd
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=58G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/r13/logs/%x_%j.log
set -euo pipefail; export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1; cd ~/wood-defect-seg; PY=$(poetry env info -p)/bin/python; mkdir -p ${OUT:-$HOME/r13/nrrd}
ls ${STATE:-$HOME/r13/after} | grep -o "DUB_[0-9]*" | sort -Vu | PYTHONPATH=${CODE:-$HOME/r13/code}/src STATE=${STATE:-$HOME/r13/after} xargs -P 6 -I{} "$PY" -c '
import os, sys, numpy as np, nibabel as nib
from pathlib import Path
from wood_seg.inference.slicer import _write_seg_nrrd
c = sys.argv[1]; im = nib.load(os.environ["STATE"] + "/" + c + ".nii.gz")
_write_seg_nrrd(np.asarray(im.dataobj).astype(np.uint8), im.affine, Path(os.environ.get("OUT", Path.home() / "r13/nrrd")) / (c + ".seg.nrrd")); print(c, flush=True)' {}
echo done
