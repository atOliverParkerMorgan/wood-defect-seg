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

`submit_prep.sh` also writes the leave-one-log-out `splits_final.json` and verifies it, because
nnU-Net writes its own random split on the first training call and the generator only runs when
that file is absent. Pass `DATASET_ID=2` to build a separate dataset and leave `Dataset001`
intact.

## 3. Screen the loss/augmentation grid on one fold (GPU partition, array job)
```bash
sbatch scripts/submit_experiments.sh                  # all configs, 4 concurrent (%4 in the script)
sbatch --array=4 scripts/submit_experiments.sh        # resubmit just one (index = line
                                                       # number in experiments/experiments.txt,
                                                       # 0-based) — e.g. after a fix
```
This is a screen. It compares configurations on fold 0 only, so it can reject one that fails
outright and cannot rank the rest. See [`experiments/README.md`](../experiments/README.md) for
why, and for the measured run-to-run noise floor that bounds what a single fold can resolve.

## 4. Run the leave-one-log-out campaign (GPU partition, 2-D array job)
```bash
DATASET_ID=2 sbatch scripts/submit_prep.sh                                   # once
DATASET_ID=2 NFOLDS=5 sbatch --array=0-54%8 scripts/submit_lolo_campaign.sh  # 11 configs x 5 folds
DATASET_ID=2 NFOLDS=5 sbatch --array=30-34 scripts/submit_lolo_campaign.sh   # just one config
```
The array index decomposes as `(experiment, fold)`, so the bound must equal
`<configs> x <folds> - 1`. Any task outside the grid is refused rather than run, and
`scripts/check_fold.py` refuses a fold the split file does not define. Both guards exist because
nnU-Net's fallback for a missing fold is a silent random 80:20 split over every case, which is a
different protocol that looks like a fold in the logs.

Budget from the measured per-epoch times in `slurm_logs/`: the nine original configs sum to
2130 s/epoch, so one fold of all of them is ~148 GPU-hours at 250 epochs, and the full campaign
is roughly 800 GPU-hours. At `%8` that is about 4 days of wall clock. The longest single run is
`e05_boundary` at 521 s/epoch, or ~36 h, which is why the campaign script asks for 72 h rather
than the 48 h `submit_folds.sh` uses.

## 5. Collect and compare
```bash
poetry run python scripts/collect_results.py --folds 5 --csv campaign.csv
poetry run python scripts/compare_experiments.py campaign.csv --baseline e02_baseline
poetry run python scripts/class_distribution.py --per-case --yaml   # dataset side, no GPU
```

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
