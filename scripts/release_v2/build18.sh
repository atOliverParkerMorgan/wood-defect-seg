#!/bin/bash
# Dataset018_WoodR12 = Dataset016 with the 31 logs of release 2026-12-18 (build_shared.py), then the sampling locations.
#SBATCH --job-name=v2-build18
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/v2/logs/%x_%j.log
set -euo pipefail
D=/home/morgaoli/wood-defect-seg/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=$D/nnUNet_results
export PYTHONPATH=/home/morgaoli/rv15/code/src OMP_NUM_THREADS=2
cd ~/wood-defect-seg
~/venvs/nnunet-master/bin/python ~/v2/run/build_shared.py 16 18 WoodR12 $D/release/final_labels_2026-12-18 $D/release/final_labels_2026-12-02 ${NP:-4}
python3 - <<PY
import json; p="$D/nnUNet_preprocessed/Dataset018_WoodR12/provenance.json"
json.dump({"code": "~/rv15/code (dub36-fix worktree, uncommitted) + ~/v2/run/build_shared.py", "release": "data/release/final_labels_2026-12-18",
           "gold": "data/raw/labels_final_v10", "built_from": "Dataset016_WoodFinal (images and gold shared)"}, open(p, "w"), indent=1)
PY
du -sh --apparent-size $D/nnUNet_preprocessed/Dataset018_WoodR12 || true
PL=$(ls $nnUNet_preprocessed/Dataset018_WoodR12/ | grep "^ptPlans__nnFoundationCNN" | sed "s/.json$//" | head -1)
echo "== locations $PL $(date)"
~/venvs/nnunet-master/bin/nnUNetv2_extract_sampling_locations -d 18 -plans_name "$PL" -c 3d_fullres -np 1 --no_pbar || \
  ~/venvs/nnunet-master/bin/nnUNetv2_extract_sampling_locations -d 18 -plans_name "$PL" -c 3d_fullres -np 1
echo "== done $(date)"; du -sh ~ | tail -1
