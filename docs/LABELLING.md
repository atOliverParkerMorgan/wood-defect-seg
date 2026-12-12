# Labelling the remaining logs with 3D Slicer

> **Historical.** The 31 unannotated logs were labelled by the `wood-seg annotate` pipeline
> instead (`docs/AGENTIC_ANNOTATION.md`). This page remains the way to predict a single log and
> to look at or correct a case in 3D Slicer. To fix the labels of a **release** by hand, use
> `scripts/slicer_edit.sh DUB_36` ([SLICER.md, Editing labels](SLICER.md#editing-labels)): its edits are kept as exact
> voxels that the label build applies last, so a rebuild keeps them.

This is the standard operating procedure for turning the trained model into corrected
ground truth for the ~34 unannotated logs. It replaces the old CVAT round-trip entirely.

## Prerequisites
- A trained model (at least `wood-seg train --fold 0` completed).
- [3D Slicer](https://www.slicer.org/) installed (5.x).

## 1. Auto-label a new log
```bash
wood-seg predict --input data/raw/new/DUB_7.zip --output predictions/DUB_7 --fold 0 --postprocess
```
This writes, in `predictions/DUB_7/`:
- `_input/DUB_7_0000.nii.gz` — the CT volume (converted from DICOM if needed)
- `DUB_7.nii.gz` — the raw labelmap
- `DUB_7.seg.nrrd` — a **named, coloured segmentation** for Slicer

> Higher quality: predict with an ensemble (`--fold all` after training all folds) or the cascade.
> To use a specific experiment's trained model instead of the default trainer, add
> `--experiment e03_no_skel` (see the [Experiments](../README.md#experiments-loss--augmentation-ablation-grid)
> section in the README).

## 2. Open in Slicer
Either drag `DUB_7_0000.nii.gz` and `DUB_7.seg.nrrd` onto the Slicer window, or use the
console helper (View ▸ Python Console):
```python
exec(open(r"C:\path\to\wood-defect-seg\slicer\load_prediction.py").read())
load_case(r"C:\path\to\wood-defect-seg\predictions\DUB_7", "DUB_7")
```
The seven classes appear as named segments (Rot, Knot, Crack, …) in the correct colours.
To open the next case in the same Slicer session, clear the scene first:
`slicer.mrmlScene.Clear(0)`. A downloaded review case (folder with `_input/` and the
`.seg.nrrd`) loads the same way: `load_case(r"C:\path\to\review\DUB_14", "DUB_14")`.

## 3. Correct
Use **Segment Editor**: Paint / Erase / Scissors / Islands, scrolling through slices.
The rare classes (rot, insect damage, crack) are where the model needs the most help —
focus there. Nothing else is required; the geometry already matches the CT.

## 4. Export the corrected labelmap
Recommended (geometry-safe): **Segmentations** module ▸ *Export to files* ▸ format **NIfTI**,
save as `DUB_7.nii.gz`. Or, in the Python console after correcting:
```python
export_correction(r"C:\path\to\wood-defect-seg\data\raw\labels\DUB_7.nii.gz")
```
Saving the edited `.seg.nrrd` also works — `wood-seg prepare` reads both.

## 5. Fold it back in and retrain
```bash
# place DUB_7_0000.nii.gz in data/raw/images/ and DUB_7.nii.gz in data/raw/labels/
wood-seg prepare --images data/raw/images --labels data/raw/labels
wood-seg plan
wood-seg train --fold 0
```
Each corrected log makes the next prediction better — an active-learning loop. Work rarest
defects first; they move the model most.

## Tips
- Keep label **values** intact on export (0–6). `wood-seg prepare` re-casts to `uint8` and
  regenerates `dataset.json`, but the integer meanings must match the class map above.
- To sanity-check a correction before retraining:
  `wood-seg evaluate --pred-dir predictions/DUB_7 --gt-dir data/raw/labels --surface`.
