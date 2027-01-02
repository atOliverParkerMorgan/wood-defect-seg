# wood-defect-seg

Voxel segmentation of internal defects (knots, rot, cracks, insect damage) in CT scans of oak
logs, with an **nnU-Net v2** pipeline and a labelling procedure that produced full voxel labels
for **31 whole logs without dense hand painting**.

![Three of the 31 logs: a CT cross-section, its labels, and the labels on a plane along the log](docs/images/logs.jpg)

*Three of the 31 logs (release 2026-12-24), chosen as clear examples: a CT cross-section, its labels, and the labels on
a plane along the log. Grey: the partly scanned ends, not scored. (`scripts/paper/make_figures.py`, also in the paper.)*

## What this repository produced

| | |
|---|---|
| Scans | 31 oak log sections (0.5-0.7 m) + 21 hand-annotated parts of 5 logs; Siemens SOMATOM Scope, 130 kV, ~0.8 × 0.8 × 0.4 mm voxels |
| Labels | 7 classes + an ignore label at the scan ends; published release `final_labels_2026-12-24`; the models were trained on `final_labels_2026-12-02` (tag `labels/2026-12-02`) |
| How | two nnU-Net models' vote → per-component decisions → per-class steps from the CT physics (bark layer, rot levels, crack redraw, knot cleanup, air → defect) → the author's corrections |
| Human input | 1,004 component decisions, 290 rot outlines chosen, the bark line approved on every log, 1,464 drawings (clicks, lines, areas) over 10 review rounds (2026-10-13 → 2026-12-02), inspection in 3D Slicer |
| Conventions | written per class in the release README (`scripts/review2/RELEASE_README_2026-12-02.md`) |

**How good the labels are** (measured, not assumed):

- *Blind point audit* (2026-11-24, release 2026-11-20): the author named the class of 720 random
  voxels from the CT alone. Precision of the label: wood 0.98, bark 0.92, knot 0.88, insect 0.86,
  rot 0.73, crack 0.69; stratified voxel accuracy 0.97. Crack misses are mostly the one-voxel
  margin the crack convention adds; rot misses lie at the decayed/sound knot boundary.
- *Procedure vs test labels*: every automatic step run on held-out predictions of the 21 test parts,
  scored against their labels: mean Dice 0.819 (wood 0.99, bark 0.94, crack 0.87, knot 0.80, rot 0.76,
  insect 0.55).
- *Known limits* (listed in the release README): two bark-edge conventions (inner bark included on
  8 logs), insect/crack contact where the author's decisions set the class, 18 of the 31 logs come
  from 7 shared stems ([`configs/stems.json`](configs/stems.json); split by stem to avoid leakage).

## Dataset v1.0, baseline model, paper

- **Dataset** `oak-ct-defects` v1.0 on Zenodo: [10.5281/zenodo.25773471](https://doi.org/10.5281/zenodo.25773471). It holds
  31 training logs (`train/`: CT, labels of 2026-12-24, and the benchmark labels of 2026-12-02 the models were trained on), 21 test
  parts (`test/`: CT, test labels, and the hand labels as drawn), the documents, tables, splits and scoring script, and the record of
  every labelling step. [`scripts/release_v1/`](scripts/release_v1/) builds and checks it (the order is in its README).
  The code calls the test set `gold` (gold v10 = the published test labels).
- **Baseline model** `oak-ct-defects-v1.0-baseline.zip` ([10.5281/zenodo.25773545](https://doi.org/10.5281/zenodo.25773545)): nnFoundationCNN (ResEnc-L) fine-tuned for 300 epochs on the
  31 logs, scored on the test set: mean Dice 0.780 against the test labels and 0.741 against the hand labels (classes
  1-6, 5 test logs); model card, scores and checksums beside it
  ([`export_model.sh`](scripts/release_v1/export_model.sh)). It needs nnU-Net 2.9, which was not on PyPI on
  2026-12-12 (the model card names the commit it was tested with):

  ```bash
  pip install "nnunetv2 @ git+https://github.com/MIC-DKFZ/nnUNet.git@ced6fd741e14310626b44bd11d9b6512fe04275c"
  export nnUNet_results=$PWD/results                  # where the zip is installed
  nnUNetv2_install_pretrained_model_from_zip oak-ct-defects-v1.0-baseline.zip
  nnUNetv2_predict_streaming -i CT_DIR -o OUT_DIR -d Dataset016_WoodFinal -c 3d_fullres -f 5 \
      -tr PretrainedTrainer_300ep -p ptPlans__nnFoundationCNN____Spacing__0.65_0.40_0.65___Norm__Z
  # CT_DIR holds <case>_0000.nii.gz (the dataset's ct.nii.gz, renamed); about 14 GB of RAM per whole log
  # V100/P100 (compute capability < 7.5): install torch from https://download.pytorch.org/whl/cu126 first
  ```

- **Paper**: [docs/paper/v1/](docs/paper/v1/) (`main.tex`; every number and table comes from the scores through
  `scripts/paper/make_tables.py`, see its README).

Show it: [docs/SLICER.md](docs/SLICER.md) (`scripts/slicer_all.sh`: all logs in 3D Slicer, for presenting;
`scripts/slicer_edit.sh DUB_36`: fix a log's labels by hand, kept through rebuilds).
Docs: how the labels were built [docs/AGENTIC_ANNOTATION.md](docs/AGENTIC_ANNOTATION.md),
[docs/DEFECT_ANNOTATION_GUIDE.md](docs/DEFECT_ANNOTATION_GUIDE.md); lessons and environment
[docs/AGENT_NOTES.md](docs/AGENT_NOTES.md); cluster [docs/CLUSTER.md](docs/CLUSTER.md).

The repository has two halves that share one package (`src/wood_seg`) and one CLI (`wood-seg`):

1. **Model training and prediction:** dataset build, planning, leave-one-log-out splits,
   a config-driven nnU-Net trainer (compound loss, rare-class sampling, opt-in augmentation),
   prediction with 3D Slicer export, rule-based postprocessing, evaluation and the benchmark.
2. **Labelling the unannotated logs** (`wood-seg annotate …`): model votes, then per-class
   steps that rebuild each class from the CT (bark layer, rot levels, crack redraw, knots near
   the bark, background, air inside the log, the user's pins), with review pages for a human.

The work grew out of a bachelor thesis (`docs/thesis/text.tex`) and a dataset paper
(`docs/thesis/dataset_paper/`).

Every release and gold version: [docs/VERSIONS.md](docs/VERSIONS.md); the history: [docs/TIMELINE.md](docs/TIMELINE.md).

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

GitHub Actions runs the same on every push and pull request
([`.github/workflows/tests.yml`](.github/workflows/tests.yml)).

On ClusterFIT, read [docs/CLUSTER.md](docs/CLUSTER.md) and the partition table in
[CLAUDE.md](CLAUDE.md) first: heavy work goes through `sbatch`, never the login node.

---

## Data layout

```
data/raw/images/             CT per case: <case>_0000.nii.gz (or <case>.nii.gz, a DICOM dir, <case>.zip)
data/raw/labels/             hand labels per case (<case>.nii.gz or Slicer <case>.seg.nrrd); never written
data/raw/labels_final_v*/    the test labels ("gold"), rebuilt by `annotate final-gold` (cluster)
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
wood-seg bench-eval --pred-dir <preds> --out results/bench/<model>.json   # benchmark scoring vs the test labels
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
slicer/                 release browser for presenting (browse_release, overview_cache; scripts/slicer_all.sh) and console helpers
scripts/                Slurm submit scripts and one-off tools; index in scripts/README.md
tests/                  unit tests (+ slow end-to-end smoke test)
docs/                   guides, notes, specs/plans, thesis and paper; index in docs/README.md
```
