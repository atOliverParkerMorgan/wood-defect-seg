# Running on ClusterFIT / Slurm (optional)

Training is GPU-heavy; ClusterFIT (or any Slurm cluster) is the practical place to run it.
This is intentionally thin — the `wood-seg` CLI is a normal command, so a minimal `sbatch`
wrapper is all that's needed. A template lives at [`scripts/submit_slurm.sh`](../scripts/submit_slurm.sh).

## One-off preprocessing (CPU partition)
```bash
sbatch --partition=cpu --time=04:00:00 --cpus-per-task=8 --mem=32G \
  --wrap="cd $PWD && poetry run wood-seg plan"
```

## Training (GPU partition, A100 40 GB recommended)
```bash
sbatch --partition=gpu --gres=gpu:a100:1 --time=24:00:00 --cpus-per-task=8 --mem=48G \
  --wrap="cd $PWD && poetry run wood-seg train --fold 0"
```

## Notes
- Set `WOODSEG_DATA_ROOT` (and optionally `WOODSEG_CONFIG_DIR`) in the job so the workers
  find the data and config — e.g. `export WOODSEG_DATA_ROOT=/scratch/$USER/wood/data`.
- Cap CPU threads on shared nodes: `export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`.
- Disable torch.compile if it misbehaves on the cluster: `export nnUNet_compile=0`.
- Train all folds (submit fold 0..N-1) for an ensemble, which noticeably improves the
  auto-labels used in the [labelling loop](LABELLING.md).
