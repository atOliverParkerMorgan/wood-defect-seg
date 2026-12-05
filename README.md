# wood-defect-seg

Voxel segmentation of internal defects (knots, rot, cracks, insect damage) in CT scans of oak
logs, with an **nnU-Net v2** pipeline and a labelling procedure that produced full voxel labels
for **31 whole logs without hand painting**.

## What this repository produced

| | |
|---|---|
| Scans | 31 oak log sections (0.5-0.7 m) + 21 hand-annotated parts of 5 logs; Siemens SOMATOM Scope, 130 kV, ~0.8 × 0.8 × 0.4 mm voxels |
| Labels | 7 classes + an ignore label at the scan ends; current release `final_labels_2026-12-02` (tag `labels/2026-12-02`) |
| How | two nnU-Net models' vote → per-component decisions → per-class steps from the CT physics (bark layer, rot levels, crack redraw, knot cleanup, air → defect) → the author's corrections |
| Human input | 1,004 component decisions, bark line approved on every log, 1,471 drawn pins over 10 review rounds (2026-10-13 → 2026-12-02); no voxel painting |
| Conventions | written per class in the release README (`scripts/review2/RELEASE_README_2026-12-02.md`) |

**How good the labels are** (measured, not assumed):

- *Blind point audit* (2026-11-24, release 2026-11-20): the author named the class of 720 random
  voxels from the CT alone. Precision of the label: wood 0.98, bark 0.92, knot 0.88, insect 0.86,
  rot 0.73, crack 0.69; stratified voxel accuracy 0.97. Crack misses are mostly the one-voxel
  margin the crack convention adds; rot misses lie at the decayed/sound knot boundary.
- *Procedure vs gold*: every automatic step run on held-out predictions of the 21 annotated parts,
  scored against gold v10: mean Dice 0.819 (wood 0.99, bark 0.94, crack 0.87, knot 0.80, rot 0.76,
  insect 0.55).
- *Known limits* (listed in the release README): two bark-edge conventions (inner bark included on
  8 logs), insect/crack contact where the author's decisions set the class, 18 of the 31 logs come
  from 7 shared stems (`configs/stems.json` on branch `sawmill-layers`; split by stem to avoid leakage).

Show it: [docs/SLICER.md](docs/SLICER.md) (`scripts/slicer_all.sh`: all logs in 3D Slicer, for presenting).
Docs: how the labels were built [docs/AGENTIC_ANNOTATION.md](docs/AGENTIC_ANNOTATION.md),
[docs/DEFECT_ANNOTATION_GUIDE.md](docs/DEFECT_ANNOTATION_GUIDE.md); lessons and environment
[docs/AGENT_NOTES.md](docs/AGENT_NOTES.md); cluster [docs/CLUSTER.md](docs/CLUSTER.md).

---

## Classes

| idx | class | idx | class | idx | class |
|----|-------|----|-------|----|-------|
| 0 | Background | 3 | Rot | 6 | Insect damage |
| 1 | Healthy wood | 4 | Bark | 7 | Ignore (scan ends, logs only) |
| 2 | Knot | 5 | Crack | | |

Rot and insect damage are rare (well under 1 % of voxels), and the training pipeline is tuned for that.

---

## Model pipeline

The rest of this page is the nnU-Net pipeline: ResEnc-L, a compound loss with skeleton recall,
rare-class handling and rule-based cleanup, all driven by configs. Labelling loop for a new log:

```
wood-seg predict  →  open CT + .seg.nrrd in 3D Slicer  →  correct  →  export labelmap  →  wood-seg prepare  →  wood-seg train
```

---

## Setup (confirm once)

Requires Python 3.10+, a CUDA 12.4 GPU for training (CPU works for the smoke test), and
[Poetry](https://python-poetry.org/). Then one command:

```bash
./setup.sh
```

`setup` installs dependencies, registers the custom trainer into nnU-Net, runs the fast
unit tests, and (unless you pass `--skip-smoke`) runs the full synthetic
end-to-end smoke test. Configuration lives in [`configs/`](configs/); data location is set
by `WOODSEG_DATA_ROOT` (see [`.env.example`](.env.example), default `./data`).

> PyTorch is pinned to `+cu124`. On a CPU-only machine, install the CPU wheels instead
> (see [`requirements.txt`](requirements.txt)) before running `setup`.

---

## Data layout (standalone)

Put your source data here (nothing is shared with the old thesis repo):

```
data/raw/images/   # CT per log: <case>.nii.gz, or <case>_0000.nii.gz, or a DICOM dir / <case>.zip
data/raw/labels/   # labels per log: <case>.nii.gz (or Slicer <case>.seg.nrrd)
```

The 6 already-annotated logs seed training — copy their image/label NIfTI pairs from your
existing `Dataset001` (e.g. under `vscode/backup/.../nnUNet_raw/...`) into `data/raw/`.
`nnUNet_raw`, `nnUNet_preprocessed`, and `nnUNet_results` are created under `data/`.

---

## Workflow

```bash
# 1. Build the nnU-Net dataset from (image, label) pairs
wood-seg prepare --images data/raw/images --labels data/raw/labels

# 2. (optional) split each log into longitudinal sub-volumes to enlarge the tiny pool
wood-seg split-volumes                 # -> Dataset002_WoodDefectsSplit

# 3. Plan + preprocess (ResEnc-L)
wood-seg plan                          # add: --dataset-id 2  if you split

# 4. Train (leave-one-log-out splits are written automatically)
wood-seg train --fold 0                # --device cpu to test without a GPU

# 5. Auto-label a NEW log and get a 3D Slicer segmentation
wood-seg predict --input data/raw/new/DUB_7.zip --output predictions --fold 0 --postprocess

# 6. Correct in 3D Slicer, then feed the correction back in and retrain
#    (see docs/LABELLING.md)
```

Other commands: `wood-seg postprocess`, `wood-seg evaluate --surface`, `wood-seg register-trainer`,
`wood-seg smoke-test`. Run `wood-seg --help` for all options.

For the highest label quality, train all folds for an ensemble, or use the cascade
(`wood-seg plan --configuration "3d_lowres 3d_fullres"` then train each stage). See
[docs/CLUSTER.md](docs/CLUSTER.md) for running on ClusterFIT/Slurm.

---

## Labelling workflow (predict a new log → correct in Slicer → retrain)

```bash
# Auto-label a new, unannotated log
wood-seg predict --input data/raw/new/DUB_7.zip --output predictions/DUB_7 --fold 0 --postprocess

# ...or with a specific experiment's trained model (see Experiments below)
wood-seg predict --input data/raw/new/DUB_7.zip --output predictions/DUB_7 --experiment e03_no_skel

# Best quality: predict with the full 5-fold ensemble
wood-seg predict --input data/raw/new/DUB_7.zip --output predictions/DUB_7 --fold all

# Sanity-check a correction against ground truth before folding it back in
wood-seg evaluate --pred-dir predictions/DUB_7 --gt-dir data/raw/labels --surface
```
Full step-by-step (opening in 3D Slicer, correcting, exporting, retraining) is in
[docs/LABELLING.md](docs/LABELLING.md).

**Batch auto-labelling + self-training** — the 31 unlabelled logs are the biggest
accuracy lever. `wood-seg pseudo-label` predicts a whole directory of raw logs
(resumable), staging `images/` + `labels/` for Slicer correction *and* for a
noisy-student self-training round (train on gold+pseudo → fine-tune on gold with
`--pretrained-weights`). Full recipe: [docs/SELF_TRAINING.md](docs/SELF_TRAINING.md).

**Agent-reviewed annotation of the unannotated logs** — `wood-seg annotate` turns the
teacher and student predictions into complete labels for every log, then sends only the
doubtful rot and insect-damage components to a vision agent (Claude or GLM) and, after
that, to a keyboard review page for a human. Everything is benchmarked on the annotated
logs first. See [docs/AGENTIC_ANNOTATION.md](docs/AGENTIC_ANNOTATION.md). After the final run
(2026-10-13) the labels went through review rounds on review pages where the author draws pins
(clicks, lines, areas) and the pipeline reads them (`annotation/pins.py`, `scripts/review2/`).

---

## Experiments (loss / augmentation ablation grid)

[`experiments/`](experiments/) holds 8 config overrides, each isolating one change from the
proven baseline (`e02_baseline`). Every experiment trains into its own results folder
(`nnUNetTrainerWoodDefect_<name>`) via an aliased trainer, so nothing collides and they can
run concurrently.

| dir | change |
|---|---|
| `e01_plain_dcce` | ablation floor: plain DC+CE, no class weighting, no extra loss terms |
| `e02_baseline` | proven thesis loss: weighted CE + Dice + skeleton recall |
| `e03_no_skel` | baseline minus skeleton recall |
| `e04_rare_w20` | rare-class CE weight doubled (10 → 20) |
| `e05_boundary` | baseline + boundary loss, 50-epoch warmup |
| `e06_blob` | baseline + blob loss on rot/crack/insect damage |
| `e07_copy_paste` | baseline + copy-paste augmentation of rare defects |
| `e08_no_mirror` | baseline with trunk-axis mirroring disabled |
| `e09_focal_tversky` | weighted CE + Dice + recall-biased focal Tversky on rot/crack/insect |

```bash
# Run one locally (or point a single Slurm job at it, see docs/CLUSTER.md)
wood-seg train --fold 0 --experiment e03_no_skel
wood-seg predict --input data/raw/new/DUB_7.zip --output predictions --experiment e03_no_skel

# Run all 8 on Slurm (array job, 4 concurrent by default — see scripts/submit_experiments.sh)
sbatch scripts/submit_experiments.sh

# Resubmit just one (array index = 0-based line number in experiments/experiments.txt)
sbatch --array=4 scripts/submit_experiments.sh   # e05_boundary

# Compare finished runs — table sorted by mean foreground Dice, best first
poetry run python scripts/collect_results.py
poetry run python scripts/collect_results.py --csv results_summary.csv
```

---

## What's implemented

**Unified compound loss** ([`training/losses.py`](src/wood_seg/training/losses.py)) — one clean
module replacing the thesis' two divergent skeleton-recall variants. Configurable via
[`configs/loss.yaml`](configs/loss.yaml):

- **On by default** (reproduces the thesis' best 0.813 Dice): inverse-frequency **weighted CE**
  + **soft Dice** + efficient **skeleton recall** (downsampled, threaded, every-N-steps, on the
  full-res deep-supervision head).
- **Off by default** (implemented + tested): **Boundary loss** (Kervadec — signed distance
  transform with the plan's physical spacing, so the anisotropic 0.406/0.766 mm axes are
  weighted correctly) and **Blob loss** (Kofler — per-connected-component Dice, instance-aware
  for the rare classes).

**Single trainer** ([`training/nnunet_trainer.py`](src/wood_seg/training/nnunet_trainer.py)) —
`nnUNetTrainerWoodDefect` collapses the old four variants. Extreme-imbalance handling:
foreground oversampling 0.67, rare-case duplication, and patch-centring on the rare label.

**Wood augmentation** ([`training/augmentation.py`](src/wood_seg/training/augmentation.py)) —
opt-in: longitudinal-mirror removal, synthetic rare-class **copy-paste** (real rot/insect/crack
blobs pasted near their anatomical hosts), and **procedural cracks**. Off by default so the core
reproduces the proven setup.

**3D Slicer bridge** ([`inference/slicer.py`](src/wood_seg/inference/slicer.py)) — predictions
export as named/coloured `.seg.nrrd` you open directly in Slicer's Segment Editor; corrected
segmentations read back for retraining. Console helper: [`slicer/load_prediction.py`](slicer/load_prediction.py).

**Rule-based postprocessing** ([`postprocessing/rules.py`](src/wood_seg/postprocessing/rules.py))
and **evaluation** with Dice/IoU + optional HD95/ASSD ([`evaluation/metrics.py`](src/wood_seg/evaluation/metrics.py)).

---

## Repository map

```
configs/            dataset.yaml · loss.yaml · training.yaml   (edit these — single source of truth)
src/wood_seg/
  config.py env.py                                             class map, spacing, nnU-Net env
  data/       dicom · prepare · split_volumes · splits         raw -> nnU-Net dataset
  training/   losses · augmentation · nnunet_trainer · register
  inference/  predict · slicer                                 predict -> 3D Slicer
  postprocessing/ rules · cli
  evaluation/ metrics
  annotation/ consensus · components · bark/ · rot/ · crack/ · knot · background · voids
              reconcile · seam · pins · edits · final_gold       the labelling procedure (wood-seg annotate)
  smoke.py                                                     synthetic end-to-end test
configs/rulings/ · configs/edits.json · configs/pins_deleted.json   per-log decisions read by the build
slicer/             browse_release · overview_cache (scripts/slicer_all.sh) · load_prediction (Slicer console)
scripts/            final_labels/ · review2/ (review rounds, release READMEs) · Slurm submit scripts
tests/              unit tests + slow end-to-end
docs/               AGENT_NOTES · AGENTIC_ANNOTATION · DEFECT_ANNOTATION_GUIDE · LABELLING · CLUSTER · SLICER
```

See [docs/LABELLING.md](docs/LABELLING.md) for the full annotate-with-Slicer standard operating procedure.
