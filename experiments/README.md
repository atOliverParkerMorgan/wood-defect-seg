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
| `e09_focal_tversky` | `e03` + focal Tversky on rot/crack/insect | Does a recall-biased term help? (it diverged; see below) |
| `e10_copy_paste_v2` | `e07` with soft carving, preserved intensity, radial placement | Was `e07`'s gain the augmentation or its seams? |
| `e02b_baseline_repeat` | nothing; a plain repeat of `e02` | How much does one run move on its own? |

`e09` is built on `e03`, not on `e02`, so it changes two things at once. Read it accordingly.

`e02b` is not an ablation. It measures the run-to-run noise floor, which is the number every
"these configurations do not differ" claim rests on. The July 2026 grid produced that number by
accident: `e06_blob` ran twice on the identical fold with identical settings and scored 0.7876
and 0.7832, a gap of **0.0044**, while the entire spread across `e01`–`e05` and `e08` was
**0.0057**. Six different configurations differed by barely more than one differed from itself.

## Run them

**The single-fold grid** (`submit_experiments.sh`) is a screen, not an evaluation. It compares
configurations on fold 0 only, so it can reject a configuration that fails outright and cannot
rank the rest. Use it to triage; use the campaign below to conclude.

```bash
# screen: whole grid on one fold, 4 concurrent
sbatch scripts/submit_experiments.sh

# one experiment on its own
sbatch --gres=gpu:a100_40:1 --wrap \
  "poetry run wood-seg train --fold 0 --experiment e05_boundary --device cuda"
```

**The leave-one-log-out campaign** runs every configuration against every fold. Prepare first,
which now also writes the real split and verifies it:

```bash
DATASET_ID=2 sbatch scripts/submit_prep.sh                                  # 21 cases, 5 logs
DATASET_ID=2 NFOLDS=5 sbatch --array=0-54%8 scripts/submit_lolo_campaign.sh # 11 configs x 5 folds
```

The array bound must equal `<configs> x <folds>`; the script refuses any task outside the grid
rather than training a fold that does not exist. That guard matters: nnU-Net's fallback for a
missing fold is a silent random 80:20 split over every case, and in the July 2026 sweeps that
fallback manufactured a spurious sixth "fold" whose score was then reported as the low end of
the fold range.

## Compare results

```bash
poetry run python scripts/collect_results.py --fold 0 --csv results_summary.csv   # one fold
poetry run python scripts/collect_results.py --folds 5 --csv campaign.csv         # all folds
poetry run python scripts/compare_experiments.py campaign.csv --baseline e02_baseline
```

Two cautions the tools print for you. Compare two configurations only on the folds **both**
completed: in the July 2026 sweeps `e06` and `e07` sat 0.0014 apart on fold 0 and 0.035 apart
once the four shared folds were averaged. And insect damage is absent from `dub_11` and `dub_5`
entirely, so folds holding those logs out score six classes while the rest score seven, which
makes their mean foreground Dice values not directly comparable.

## Add a new experiment

1. `mkdir experiments/e11_myidea`
2. Drop in a `loss.yaml` and/or `training.yaml` with **only** the keys you change.
3. Append `e11_myidea` to [`experiments.txt`](experiments.txt). Append, never insert: the Slurm
   array index is that file's line order, so inserting above remaps every earlier index and
   silently reassigns jobs that are already queued.
4. Bump the `--array` upper bound in
   [`scripts/submit_experiments.sh`](../scripts/submit_experiments.sh), and in
   [`scripts/submit_lolo_campaign.sh`](../scripts/submit_lolo_campaign.sh) remember the bound
   there is `<configs> x <folds> - 1`.
