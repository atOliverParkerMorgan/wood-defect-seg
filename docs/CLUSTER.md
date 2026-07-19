# Running on ClusterFIT / Slurm

Training is GPU-heavy; preprocessing is CPU/disk-heavy. Neither belongs on the frontend —
everything below submits to Slurm. Scripts live in [`scripts/`](../scripts/).

## 1. Prepare + plan (CPU partition, no GPU wasted)
```bash
sbatch scripts/submit_prep.sh
IMAGES=data/raw/images LABELS=data/raw/labels sbatch scripts/submit_prep.sh   # custom paths
NP=1 sbatch scripts/submit_prep.sh                                            # cut preprocessing
                                                                               # workers if it
                                                                               # crashes (disk/RAM)
```
Prints `df -h` / `quota -s` up front — nnU-Net's preprocessing failure mode (blosc2
"Error while setting the slice") is a cryptic symptom of running out of disk space/quota
mid-write, not an out-of-memory error, so check this if a run dies partway through.

## 2. Train a single model (GPU partition)
```bash
sbatch scripts/submit_slurm.sh                       # fold 0, default trainer, a100_40
FOLD=1 sbatch scripts/submit_slurm.sh                 # a different fold
sbatch --gres=gpu:a100_80:1 scripts/submit_slurm.sh   # override GPU type
```

## 3. Run the full 8-experiment loss/augmentation grid (GPU partition, array job)
```bash
sbatch scripts/submit_experiments.sh                  # all 8, 4 concurrent (%4 in the script)
sbatch --array=4 scripts/submit_experiments.sh        # resubmit just one (index = line
                                                       # number in experiments/experiments.txt,
                                                       # 0-based) — e.g. after a fix
```
See the [Experiments](../README.md#experiments-loss--augmentation-ablation-grid) section in
the README for what each of the 8 configs changes, and how to compare results afterwards.

## Notes
- Set `WOODSEG_DATA_ROOT` (and optionally `WOODSEG_CONFIG_DIR`) in the job so the workers
  find the data and config — e.g. `export WOODSEG_DATA_ROOT=/scratch/$USER/wood/data`.
  Prefer scratch/project storage over `$HOME` — home directories are often quota-limited
  and preprocessing writes many GB.
- Cap CPU threads on shared nodes: `export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`.
- Disable torch.compile if it misbehaves on the cluster: `export nnUNet_compile=0`.
- Train all folds (submit fold 0..N-1) for an ensemble, which noticeably improves the
  auto-labels used in the [labelling loop](LABELLING.md).
- Watch a running job without epoch-by-epoch spam — every 10th epoch line plus the final
  validation Dice:
  ```bash
  for log in slurm_logs/wood-exp_*.log; do
    echo "=== $(basename "$log") ==="
    grep -E "Epoch [0-9]*0$" "$log"
    echo "--- final ---"
    grep -E "Mean Validation Dice|New best EMA pseudo Dice" "$log" | tail -5
  done
  ```
