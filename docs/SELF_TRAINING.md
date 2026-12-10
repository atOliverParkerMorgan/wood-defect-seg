# Using the 34 unlabeled logs: self-training + pretrained weights

> **Historical (2026-09).** Written when 6 logs were labelled. The teacher and student it
> describes became the voters of the labelling pipeline (`docs/AGENTIC_ANNOTATION.md`), and the
> 31 logs now have labels of their own (`docs/AGENT_NOTES.md`). The commands still work.

With 6 labeled logs and 34 unlabeled ones, the biggest accuracy lever is not the loss
function — it is the unlabeled data. This document is the practical recipe. It uses
only nnU-Net's built-in mechanisms (`-pretrained_weights`, plans transfer), all wrapped
in `wood-seg` commands.

## The idea (noisy-student self-training)

1. **Teacher**: train the best config on the 6 gold logs (ideally all folds → ensemble).
2. **Pseudo-label**: predict all 34 unlabeled logs with the teacher ensemble.
3. **Student**: train from scratch on gold + pseudo (40 logs). The student sees far more
   anatomy/defect variety; label noise on 34 logs is offset by volume, and nnU-Net's
   augmentation acts as the "noise" in noisy-student.
4. **Fine-tune** the student on the 6 gold logs only (short run) so the final weights
   are calibrated to clean labels.
5. Predict the 34 logs again → **better starting labels for 3D Slicer correction**.
   Every log you correct then moves from the pseudo pool to the gold pool — the loop
   compounds.

Steps 3–4 typically buy several Dice points in the low-label regime; even skipping
step 4 (just using the student) usually beats the teacher.

## Commands

```bash
# 0. One-time: put the unlabeled logs (NIfTI / DICOM dir / .zip) in data/raw/unlabeled/

# 1. Teacher: all leave-one-log-out folds of the chosen config (array job, folds 0-5)
EXP=e02_baseline sbatch scripts/submit_folds.sh

# 2. Pseudo-label all unlabeled logs with the fold ensemble (GPU job, resumable)
UNLABELED=data/raw/unlabeled FOLDS="0 1 2 3 4 5" EXP=e02_baseline \
  sbatch scripts/submit_pseudo.sh
# -> data/pseudo/images + data/pseudo/labels (+ per-case .seg.nrrd for Slicer)

# 3. Student: combined dataset (id 11), same plans as Dataset001 so weights transfer
wood-seg prepare --images data/raw/images --images data/pseudo/images \
                 --labels data/raw/labels --labels data/pseudo/labels --dataset-id 11
wood-seg plan --dataset-id 11 --plans-from 1        # transplant plans, then preprocess
DATASET_ID=11 EXP=e02_baseline sbatch scripts/submit_folds.sh   # or a single fold

# 4. Fine-tune on gold only, warm-started from the student
PRETRAINED=$WOODSEG_DATA_ROOT/nnUNet_results/Dataset011_WoodDefects/<trainer>__nnUNetResEncUNetLPlans__3d_fullres/fold_0/checkpoint_final.pth \
  EXP=e02_baseline sbatch scripts/submit_folds.sh

# 5. Re-label for Slicer with the improved model, correct, repeat
UNLABELED=data/raw/unlabeled FOLDS="0 1 2 3 4 5" EXP=e02_baseline \
  sbatch scripts/submit_pseudo.sh
```

Notes:
- `plan --plans-from 1` copies Dataset001's plans onto Dataset011 instead of re-planning
  (fingerprint → `nnUNetv2_move_plans_between_datasets` → preprocess). This guarantees an
  identical architecture, which `--pretrained-weights` needs to load cleanly.
- On duplicate case ids, `prepare` keeps the FIRST occurrence — list gold dirs before
  pseudo dirs so a corrected log automatically supersedes its pseudo-label.
- `predict` / `pseudo-label` default to the dataset id in `configs/dataset.yaml` (1). To
  predict with the **student** trained at step 3, pass `--dataset-id 11` explicitly;
  without it you silently get the gold-only Dataset001 model. Step 4 fine-tunes back into
  Dataset001, so step 5 needs no flag.
- Pseudo-labelling is resumable: killed jobs can be resubmitted; finished cases are skipped.
- Keep pseudo-label quality honest: predict with the full fold ensemble (`FOLDS="0 1 2 3 4 5"`),
  keep `--postprocess` on, and spot-check a few cases in Slicer before training on them.

## True self-supervised pretraining (optional, heavier)

Self-training above needs no new framework and exploits your labels. If you want
label-free pretraining as well (masked-image-modelling on all 40 raw volumes), the
nnU-Net team's **nnssl** framework (OpenMind, Wald et al.) produces checkpoints that
fine-tune via the same `--pretrained-weights` flag. That is a separate pretraining
codebase and GPU budget — worth it mainly if self-training plateaus.
