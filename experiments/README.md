# Experiments

Each subdirectory is a **config override**: it contains only the `*.yaml` files that
differ from the repo's base [`configs/`](../configs). At run time, `WOODSEG_CONFIG_DIR`
points at the experiment dir; any file it doesn't contain is inherited from `configs/`.

Every experiment trains into its **own** nnU-Net results folder, because
`--experiment NAME` installs an alias trainer `nnUNetTrainerWoodDefect_NAME`. Nothing
overwrites anything, so you can run the whole grid at once and compare afterwards.

All experiments use the **ResEnc-L** plan and a shared **250-epoch screening budget**
(vs the 1000-epoch production run) so the grid finishes in reasonable wall-clock. Once
you pick a winner, retrain it at 1000 epochs for the final model.

| Name | Changes vs baseline | Question it answers |
|------|--------------------|---------------------|
| `e01_plain_dcce` | plain nnU-Net DC+CE; no weighting, no extra terms | How much does all the loss engineering buy? (floor) |
| `e02_baseline` | the proven thesis loss (weighted CE + Dice + skeleton recall) | Reference point |
| `e03_no_skel` | baseline minus skeleton recall | Contribution of skeleton recall to thin cracks/tunnels |
| `e04_rare_w20` | rare-class CE weight 10 → 20 | Does more weight help insect damage, or add false positives? |
| `e05_boundary` | baseline + boundary loss (warmup 50) | Does boundary loss tighten knot/bark surfaces? |
| `e06_blob` | baseline + blob loss on rot/crack/insect | Does per-instance loss find small isolated defects? |
| `e07_copy_paste` | baseline + copy-paste of real rare blobs | Does synthetic rare-class augmentation help recall? |
| `e08_no_mirror` | baseline, no mirroring along the trunk axis | Is trunk-axis mirroring anatomically harmful? |

## Run them

From the repo root on the cluster, after `wood-seg prepare` + `wood-seg plan`:

```bash
# whole grid as a Slurm array (4 concurrent; you have the cluster to yourself)
sbatch scripts/submit_experiments.sh

# one experiment on its own
sbatch --gres=gpu:a100_40:1 --wrap \
  "poetry run wood-seg train --fold 0 --experiment e05_boundary --device cuda"
```

## Compare results

```bash
poetry run python scripts/collect_results.py --fold 0 --csv results_summary.csv
```

## Add a new experiment

1. `mkdir experiments/e09_myidea`
2. Drop in a `loss.yaml` and/or `training.yaml` with **only** the keys you change.
3. Add `e09_myidea` to [`experiments.txt`](experiments.txt).
4. Bump the `--array` upper bound in [`scripts/submit_experiments.sh`](../scripts/submit_experiments.sh).
