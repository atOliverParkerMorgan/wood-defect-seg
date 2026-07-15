# wood-defect-seg

A clean, production-focused **nnU-Net v2** pipeline for segmenting defects in CT scans of
oak logs, built to **auto-label the remaining unannotated logs** and correct them in
**3D Slicer**. It distils the best ideas from the Bachelor thesis (ResEnc-L nnU-Net,
compound loss with skeleton recall, rare-class handling, rule-based cleanup) into one
lean, config-driven package — no CVAT, no MONAI dual-stack, no research bloat.

The labelling loop:

```
wood-seg predict  →  open CT + .seg.nrrd in 3D Slicer  →  correct  →  export labelmap  →  wood-seg prepare  →  wood-seg train
```

---

## Classes

| idx | class | idx | class | idx | class |
|----|-------|----|-------|----|-------|
| 0 | Background | 3 | Rot | 6 | Insect damage |
| 1 | Healthy wood | 4 | Bark | | |
| 2 | Knot | 5 | Crack | | |

Rot (~0.13 %) and insect damage (~0.007 %) are extremely rare — the whole pipeline is tuned around that.

---

## Setup (confirm once)

Requires Python 3.10+, a CUDA 12.4 GPU for training (CPU works for the smoke test), and
[Poetry](https://python-poetry.org/). Then one command:

```powershell
# Windows / PowerShell
./setup.ps1
```
```bash
# Linux / macOS
./setup.sh
```

`setup` installs dependencies, registers the custom trainer into nnU-Net, runs the fast
unit tests, and (unless you pass `-SkipSmoke` / `--skip-smoke`) runs the full synthetic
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
  smoke.py                                                     synthetic end-to-end test
slicer/load_prediction.py                                      run in Slicer's Python console
scripts/            make_smoke_dataset.py · submit_slurm.sh
tests/              unit tests + slow end-to-end
docs/               LABELLING.md · CLUSTER.md
```

See [docs/LABELLING.md](docs/LABELLING.md) for the full annotate-with-Slicer standard operating procedure.
