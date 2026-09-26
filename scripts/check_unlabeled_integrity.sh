#!/bin/bash
# CPU Slurm job: verify every flattened unlabeled NIfTI actually decompresses/reads
# cleanly. Cheap insurance after finding two truncated zips (DUB_6, DUB_32) in the
# same batch — a zip's container structure surviving doesn't guarantee the NIfTI
# payload inside wasn't also cut off mid-write.
#
# Usage (from repo root):
#   sbatch scripts/check_unlabeled_integrity.sh
#SBATCH --job-name=check-unlabeled
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm_logs/%x_%j.log

set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs

echo "== checking data/raw/unlabeled integrity on $(hostname) =="

poetry run python -u -c "
import sys
import zipfile
import nibabel as nib
import numpy as np
from pathlib import Path

d = Path('data/raw/unlabeled')
bad = []

files = sorted(d.glob('*.nii.gz')) + sorted(d.glob('*.nii'))
print(f'checking {len(files)} NIfTI file(s)', flush=True)
for f in files:
    try:
        img = nib.load(str(f))
        arr = np.asarray(img.dataobj)  # forces full decompression/read
        print(f'{f.name}: OK  shape={arr.shape}  range=[{arr.min():.0f}, {arr.max():.0f}]', flush=True)
    except Exception as e:
        print(f'{f.name}: FAILED - {e}', flush=True)
        bad.append(f.name)

# DUB_6 / DUB_32 proved this exact batch has truncated-write zips — these DICOM
# bundles come from the same transfer, so actually verify them instead of skipping.
zips = sorted(d.glob('*.zip'))
print(f'checking {len(zips)} DICOM .zip bundle(s)', flush=True)
for f in zips:
    try:
        if not zipfile.is_zipfile(str(f)):
            raise zipfile.BadZipFile('not a valid zip (missing/corrupt EOCD)')
        with zipfile.ZipFile(str(f)) as z:
            first_bad = z.testzip()  # reads every member, checks CRC32
            if first_bad is not None:
                raise zipfile.BadZipFile(f'CRC mismatch in member {first_bad}')
            n = len(z.namelist())
        print(f'{f.name}: OK  ({n} entries, CRC verified)', flush=True)
    except Exception as e:
        print(f'{f.name}: FAILED - {e}', flush=True)
        bad.append(f.name)

total = len(files) + len(zips)
print(f'== done: {total - len(bad)}/{total} files OK ==', flush=True)
if bad:
    print(f'== BAD FILES: {bad} ==', flush=True)
    sys.exit(1)
"
