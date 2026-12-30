# scripts/

Slurm submit scripts and stand-alone tools. Paths here are referenced from Slurm commands,
docs and the cluster's run folders, so files are not moved; this page groups them instead.
Every `submit_*.sh` is an `sbatch` script: read its header for the partition, time and
variables it takes, and the partition table in `CLAUDE.md` before changing `--time`/`--mem`.

## Model training and evaluation

| script | what it does |
|---|---|
| `submit_prep.sh` | CPU job: `prepare` + `plan` (build the raw dataset, plan and preprocess) |
| `submit_slurm.sh` | GPU job: one training run |
| `submit_folds.sh` | GPU array: every cross-validation fold of one configuration |
| `submit_experiments.sh` | GPU array: one task per line of `experiments/experiments.txt` (the single-fold screen) |
| `submit_lolo_campaign.sh` | GPU array: every experiment x every leave-one-log-out fold (`docs/NEXT_EXPERIMENTS.md`) |
| `check_fold.py` | refuses a fold the split file does not define, and checks the split is leave-one-log-out |
| `class_distribution.py` | class voxel counts from the label volumes (`class_freqs` in `configs/dataset.yaml`) |
| `collect_results.py` | table of finished runs from nnU-Net's `summary.json` files |
| `compare_experiments.py` | paired per-fold comparison of experiments from `collect_results.py --csv` |
| `plot_training.py` | training-curve figures for the dataset paper |
| `make_smoke_dataset.py` | a small synthetic 7-class dataset |
| `benchmark/` | the benchmark: build Dataset012, train an arm, score against the gold (`benchmark/README.md`) |

## Pseudo-labels and self-training

| script | what it does |
|---|---|
| `flatten_unlabeled.sh`, `check_unlabeled_integrity.sh` | CPU jobs: flatten the unlabeled zips, check every volume reads |
| `submit_pseudo.sh` | GPU job: pseudo-label every unlabeled log (resumable) |
| `submit_pseudo_array.sh` | GPU array: one log per task (for logs that fail in one job) |
| `submit_pseudo_cpu_fallback.sh` | CPU array on `amd` (~500 GB RAM): logs whose export runs out of host RAM |
| `postprocess_pseudo.sh` | CPU array: re-apply the rule-based postprocessing to pseudo-labels |
| `submit_selftrain_prep.sh` | CPU job: gold + pseudo-labels into one dataset (gold wins) |

## The labelling pipeline (`wood-seg annotate`)

| script | what it does |
|---|---|
| `submit_annotation_gold.sh` | CPU job: the pipeline on the annotated parts (held-out predictions), scored against the gold |
| `submit_annotation_cases.sh` | CPU array: per log consensus, components, filter, review images, first final labels |
| `submit_annotation_apply.sh` | CPU job: rebuild every log's final labels from its decisions |
| `submit_scan_range.sh` | CPU array: partially scanned log ends (label 7) |
| `submit_bark.sh`, `submit_rot.sh`, `submit_crack.sh`, `submit_knot.sh` | CPU arrays: the per-class steps, one log per task |
| `submit_rot_probs.sh`, `submit_rot_stage2.sh` | GPU arrays: the probability maps behind the rot levels |
| `annotation_sync.sh` | move review material between the cluster and the laptop |
| `agent_review.py`, `agent_round.sh` | agent review of candidate components from the laptop (uses a Claude subscription: ask first) |
| `cloud_annotation.py`, `cloud_bark.py` | the same in Claude Code cloud sessions (uses cloud credits: ask first) |
| `submit_nninteractive_server.sh`, `nninteractive_tunnel.sh` | nnInteractive server on a GPU node, and the laptop tunnel for 3D Slicer |
| `slicer_all.sh` | the release browser in 3D Slicer: all logs in 3D, any log on its CT (docs/SLICER.md) |
| `slicer_edit.sh` | a log in the browser's edit mode: fix its labels by hand; saved as exact voxels the build applies last |
| `slicer_review.sh` | open a case of a release in 3D Slicer; `--fetch` copies CTs |

## Dataset v1.0 and the paper

| folder | what it does |
|---|---|
| `release_v1/` | builds, checks and uploads the dataset package (conventions, audit, metadata, Croissant, `check_package.py`, `zenodo.py`), trains and scores the benchmark on the release (`phase1/`), exports the baseline model (`export_model.sh`); the order is in `release_v1/README.md` |
| `paper/` | the paper's numbers, tables and figures from the scores (`make_tables.py`, `make_plots.py`; `make_figures.py` on the cluster) and a static LaTeX check (`check_tex.py`); see `docs/paper/v1/README.md` |

## Runs that built releases (kept for provenance)

| folder | run |
|---|---|
| `final_labels/` | the final-labels run of 2026-10-13 (`final_labels/README.md`) |
| `final_review/` | the review page and report of 2026-10-19 |
| `review_fixes/` | the fixes after that review, release 2026-10-19 (`review_fixes/README.md`) |
| `review2/` | review 2: the pin page, pin targets, probes and README of each round (releases 2026-10-26 to 2026-11-20) |
| `runs/` | verbatim copies of the cluster drivers of each run home (`~/final_run`, `~/review_fix`, `~/rv2`-`~/rv8`, `~/bench/run`), which existed only on the cluster (`runs/README.md`) |

These scripts read the cluster's run folders and are not meant to be rerun as they are; reuse their
parts. Which run built which release: `docs/VERSIONS.md`.
