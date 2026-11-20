# wood-defect-seg

Segmentation of internal defects in X-ray CT scans of oak logs, with **nnU-Net v2**
(ResEnc-L preset), and the pipeline that labelled the logs nobody annotated by hand.

The repository has two halves that share one package (`src/wood_seg`) and one CLI (`wood-seg`):

1. **Model training and prediction:** dataset build, planning, leave-one-log-out splits,
   a config-driven nnU-Net trainer (compound loss, rare-class sampling, opt-in augmentation),
   prediction with 3D Slicer export, rule-based postprocessing, evaluation and the benchmark.
2. **Labelling the unannotated logs** (`wood-seg annotate …`): model votes, then per-class
   steps that rebuild each class from the CT (bark layer, rot levels, crack redraw, knots near
   the bark, background, air inside the log, the user's pins), with review pages for a human.

The work grew out of a bachelor thesis (`docs/thesis/text.tex`) and a dataset paper
(`docs/thesis/dataset_paper/`).

---

## Where things stand (2026-11)

| | |
|---|---|
| Logs | 40 scanned at CZU. 5 annotated by hand (21 sub-volumes, the **gold**); 31 labelled by the `annotate` pipeline; DUB_32's archive is truncated; DUB_7/33/38 are not in the working copy. |
| Labels | Release `data/release/final_labels_2026-11-18` (31 logs + gold `labels_final_v8`), on the cluster; release 2026-11-20 (round 7, gold v9) is being built. Zero-labour score of the pipeline against its gold: mean Dice 0.83. The gold went through the same rules as the logs, so for bark, crack, background and (since v8) insect this is partly self-agreement; `scripts/benchmark/score.sh` also scores against the untouched hand labels. Every release and gold version: [docs/VERSIONS.md](docs/VERSIONS.md). |
| Models | Teacher `d2:e02_baseline` (5 gold logs) and student `d11:e02_baseline` (gold + pseudo-labels): the voters of the pipeline. Benchmark arms on Dataset012 (release 2026-11-18 + gold v8): b05 (nnFoundationCNN fine-tuned) scores 0.776 against gold v8, ahead of both voters (0.68-0.69); b01, b02 and b05c are training. |
| Next | Freeze a dataset version for the benchmark and finish the arms. The history and a review of the project: [docs/TIMELINE.md](docs/TIMELINE.md); the benchmark plan: `docs/BENCHMARK_MODELS.md`. |

The details, and what earlier work learned, are in [docs/AGENT_NOTES.md](docs/AGENT_NOTES.md).

---

## Classes

| idx | class | idx | class | idx | class |
|----|-------|----|-------|----|-------|
| 0 | Background | 3 | Rot | 6 | Insect damage |
| 1 | Healthy wood | 4 | Bark | 7 | ignore (partially scanned log ends, the 31 logs only) |
| 2 | Knot | 5 | Crack | | |

Rot (~0.12 % of voxels) and insect damage (~0.007 %) are extremely rare, and cracks and insect
galleries are 1-3 voxels wide. Much of the training setup is about those two facts.

---

## Setup

Python 3.10+, a CUDA 12.4 GPU for training (CPU works for the smoke test), and
[Poetry](https://python-poetry.org/):

```bash
./setup.sh                 # install, register the trainer, unit tests, synthetic smoke test
./setup.sh --skip-smoke    # without the smoke test
```

Configuration lives in [`configs/`](configs/) (`dataset.yaml`, `training.yaml`, `loss.yaml`,
plus `rulings/` for per-log decisions of the labelling pipeline). The data location is set by
`WOODSEG_DATA_ROOT` (see [`.env.example`](.env.example), default `./data`).

> PyTorch is pinned to `+cu124`. On a CPU-only machine, install the CPU wheels first
> (see [`requirements.txt`](requirements.txt)).

**Unit tests without Poetry or a GPU** (what the agents use):

```bash
python -m venv /tmp/venv && /tmp/venv/bin/pip install numpy scipy scikit-image scikit-learn \
    matplotlib nibabel SimpleITK pynrrd pydicom PyYAML "typer>=0.16" pytest pillow joblib
PYTHONPATH=src /tmp/venv/bin/python -m pytest tests -q \
    --ignore=tests/test_smoke_pipeline.py --ignore=tests/test_losses.py
```

On ClusterFIT, read [docs/CLUSTER.md](docs/CLUSTER.md) and the partition table in
[CLAUDE.md](CLAUDE.md) first: heavy work goes through `sbatch`, never the login node.

---

## Data layout

```
data/raw/images/             CT per case: <case>_0000.nii.gz (or <case>.nii.gz, a DICOM dir, <case>.zip)
data/raw/labels/             hand labels per case (<case>.nii.gz or Slicer <case>.seg.nrrd); never written
data/raw/labels_final_v*/    the gold, rebuilt by `annotate final-gold` (cluster)
data/raw/unlabeled/          the unannotated logs (DUB_<n>.zip)
data/annotation/cases/<log>/ per-log state of the labelling pipeline (see docs/AGENT_NOTES.md)
data/release/                released label sets, with README, provenance and SHA256SUMS
data/nnUNet_{raw,preprocessed,results}/   created by the commands below
```

---

## Workflow: train and predict

```bash
wood-seg prepare --images data/raw/images --labels data/raw/labels   # build the nnU-Net dataset
wood-seg split-volumes          # optional: longitudinal sub-volumes of each log
wood-seg plan                   # ResEnc-L plan + preprocess (add --dataset-id N)
wood-seg gen-splits             # leave-one-log-out splits_final.json (--benchmark for Dataset012)
wood-seg train --fold 0         # --experiment <name> for an experiment's configs
wood-seg predict --input data/raw/unlabeled/DUB_7.zip --output predictions/DUB_7 --fold all --postprocess
wood-seg evaluate --pred-dir predictions/DUB_7 --gt-dir data/raw/labels --surface
wood-seg bench-eval --pred-dir <preds> --out results/bench/<model>.json   # benchmark scoring vs the gold
```

Other commands: `pseudo-label` (a whole directory of logs, resumable), `postprocess`,
`bench-table`, `register-trainer`, `smoke-test`. `wood-seg --help` lists all of them.
Correcting a prediction by hand in 3D Slicer is described in [docs/LABELLING.md](docs/LABELLING.md);
self-training on pseudo-labels in [docs/SELF_TRAINING.md](docs/SELF_TRAINING.md).

## Workflow: label the unannotated logs

`wood-seg annotate --help` lists the steps. The order, the files each step writes, and the
review pages are in [docs/AGENTIC_ANNOTATION.md](docs/AGENTIC_ANNOTATION.md); the package map
is the docstring of [`annotation/__init__.py`](src/wood_seg/annotation/__init__.py). Before
changing crack, rot or knot labels, read [docs/DEFECT_ANNOTATION_GUIDE.md](docs/DEFECT_ANNOTATION_GUIDE.md).

---

## Experiments (loss / augmentation ablation grid)

[`experiments/`](experiments/) holds config overrides, each changing one thing against the
reference `e02_baseline`. Each trains into its own results folder (`nnUNetTrainerWoodDefect_<name>`),
so runs never collide. [`experiments/README.md`](experiments/README.md) has the full table and how
to read the results; `experiments/experiments.txt` fixes the Slurm array order (append only).

| dir | change |
|---|---|
| `e01_plain_dcce` | ablation floor: plain DC+CE, no class weighting, no extra loss terms |
| `e02_baseline` | the reference: weighted CE + Dice + skeleton recall |
| `e02b_baseline_repeat` | a plain repeat of `e02`: the run-to-run noise floor |
| `e03_no_skel` | baseline minus skeleton recall |
| `e04_rare_w20` | rare-class CE weight doubled (10 → 20) |
| `e05_boundary` | baseline + boundary loss, 50-epoch warmup |
| `e06_blob` | baseline + blob loss on rot/crack/insect damage |
| `e07_copy_paste`, `e10_copy_paste_v2` | baseline + copy-paste of rare defects (v2: soft seams, radial placement) |
| `e08_no_mirror` | baseline with trunk-axis mirroring disabled |
| `e09_focal_tversky` | `e03` + recall-biased focal Tversky (diverged; see the paper) |
| `b01`-`b04` | the benchmark arms: ResEnc-L wood recipe / vanilla, PrimusV2-M, Primus-M |

```bash
wood-seg train --fold 0 --experiment e03_no_skel
sbatch scripts/submit_experiments.sh              # the single-fold grid (screen)
sbatch scripts/submit_lolo_campaign.sh            # leave-one-log-out, see docs/NEXT_EXPERIMENTS.md
poetry run python scripts/collect_results.py      # table of finished runs
```

---

## What the training code implements

- **Compound loss** ([`training/losses.py`](src/wood_seg/training/losses.py), [`configs/loss.yaml`](configs/loss.yaml)):
  inverse-frequency weighted CE + soft Dice + skeleton recall on by default; boundary, blob and
  focal Tversky terms implemented, tested and off.
- **Trainer** ([`training/nnunet_trainer.py`](src/wood_seg/training/nnunet_trainer.py)):
  `nnUNetTrainerWoodDefect`, with foreground oversampling 0.67, rare-case duplication and
  patch centring on the rarest label. [`nnunet_trainer_arch.py`](src/wood_seg/training/nnunet_trainer_arch.py)
  gives Primus-M / PrimusV2-M the same recipe for the benchmark.
- **Augmentation** ([`training/augmentation.py`](src/wood_seg/training/augmentation.py)), opt-in:
  trunk-axis mirror removal, copy-paste of real rare-class instances (fold-filtered), procedural cracks.
- **Prediction** ([`inference/`](src/wood_seg/inference/)): fold ensembles, chunked prediction for
  logs that exhaust host RAM in nnU-Net's export, and `.seg.nrrd` export for 3D Slicer.
- **Postprocessing** ([`postprocessing/rules.py`](src/wood_seg/postprocessing/rules.py)) and
  **evaluation** ([`evaluation/`](src/wood_seg/evaluation/)): Dice/IoU, HD95/ASSD, and the benchmark's
  surface Dice, clDice, insect detection F1 and bootstrap intervals over logs.

---

## Repository map

```
configs/                dataset.yaml · training.yaml · loss.yaml · rulings/ (per-log decisions)
experiments/            config overrides per experiment (+ experiments.txt, the array order)
src/wood_seg/
  cli.py config.py env.py smoke.py      CLI, class map and settings, nnU-Net paths, synthetic smoke test
  data/           DICOM/NIfTI ingestion, dataset build, sub-volumes, leave-one-log-out splits
  training/       loss, augmentation, trainers, trainer registration
  inference/      predict, chunked predict, pseudo-label, 3D Slicer export
  postprocessing/ rule-based cleanup
  evaluation/     metrics, benchmark scoring
  annotation/     the labelling pipeline (`wood-seg annotate`); map in its __init__.py
slicer/                 helpers for 3D Slicer's Python console
scripts/                Slurm submit scripts and one-off tools; index in scripts/README.md
tests/                  unit tests (+ slow end-to-end smoke test)
docs/                   guides, notes, specs/plans, thesis and paper; index in docs/README.md
```
