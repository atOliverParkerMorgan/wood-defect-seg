# Which models for the benchmark, and whether transformers are worth it now

Written 2026-10-18, when the labels of 31 whole logs became usable for training (release
`final_labels_2026-10-19`). Updates the "Deliberately not run: a transformer arm" entry of
`NEXT_EXPERIMENTS.md`, whose premise was 5 labelled logs.

## Short answer

Keep nnU-Net ResEnc-L as the main model. Add a transformer (PrimusV2-M) and a vanilla ResEnc-L as
**baselines of the benchmark**, not as candidates to replace it. The lever with the most expected value is
training ResEnc-L on the 31 corrected logs; the next ones are more context along the log and pretraining.

## Evidence

| source | finding |
|---|---|
| Isensee et al., *nnU-Net Revisited*, MICCAI 2024 ([arXiv 2404.09556](https://arxiv.org/abs/2404.09556v2)) | Under matched training, CNN U-Nets (ResEnc presets) beat SwinUNETR, nnFormer, CoTr and U-Mamba; the U-Mamba gains came from its residual blocks. |
| Wald et al., *Primus*, TMLR 2026 ([arXiv 2503.01835](https://arxiv.org/pdf/2503.01835)) | Mean DSC over 11 columns: ResEnc-L 81.48, nnU-Net 80.73, Primus-M 78.82, SwinUNETR 76.22. Primus is weakest on small datasets (50 and 105 volumes) and tiny structures: brain metastases 55.5 vs ResEnc-L 64.0, because an 8x8x8 token is larger than the lesion; 4x4x4 tokens recover 69.7. PrimusV2 (iterative patch embedding) is reported on par with ResEnc-L. |
| Wald et al., *OpenMind*, ICCV 2025 ([supplement](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Wald_An_OpenMind_for_ICCV_2025_supplemental.pdf)) | MAE pretraining + 150 epochs of fine-tuning: Primus-M +3.43 DSC, ResEnc-L +0.44 over 1000 epochs from scratch. Checkpoints (pretrained on brain MRI) on Hugging Face, e.g. `MIC-DKFZ/ResEncL-OpenMind-*`, `MIC-DKFZ/PrimusM-OpenMind-*`. |
| Roy et al., *MedNeXt-v2*, Dec 2025 ([arXiv 2512.17774](https://arxiv.org/html/2512.17774v1)) | From scratch: nnU-Net 80.57, ResEnc-L 81.65, MedNeXt-v2 82.31. Supervised CT pretraining (18k volumes): 82.95; with a 1.5x larger fine-tuning patch 83.70. CT vs MR pretraining "nearly indistinguishable" after full fine-tuning. Code said to be in the nnU-Net repository but not in nnunetv2 2.8.1 (the newest on PyPI) or visible on master (checked 2026-10-18). |
| nnU-Net master, [fine-tuning from nnssl checkpoints](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/finetuning_from_nnssl_checkpoints.md) | `nnUNetv2_preprocess_like_nnssl` + `nnUNetv2_train_pretrained ... -tr PretrainedTrainer(_Primusx)`; not in 2.8.1, so it needs a separate environment from GitHub master. |
| Forests 2026, CNNs on CT of logs ([doi 10.3390/f17040425](https://mdpi-res.com/d_attachment/forests/forests-17-00425/article_deploy/forests-17-00425.pdf)) | Names inconsistent annotation, ambiguous boundaries and the missing context of 2-D slices as the obstacles; this project's 3-D labels and conventions address the first and the last. |

## Why "more data" does not change the transformer verdict much

- The 31 logs hold about 10x the labelled voxels of the 21 gold parts, but they come from one species, one scanner
  and a labelling procedure built on the same nnU-Net family. Transformers profit from diversity and scale, which
  this does not add; they profit from pretraining, which is a separate step (below).
- The classes that matter are thin or small: cracks 1-3 voxels wide, galleries 1-3 mm, rot cores. That is the
  regime where Primus's 8x8x8 tokens lose (SBM above).
- With 5 test logs, a 1-2 Dice difference is inside the bootstrap interval. A transformer arm answers "what does a
  transformer score here" (a benchmark baseline), not "is it better".

## The benchmark (scripts/benchmark/, experiments b01-b04)

- Dataset012_WoodBench: 21 gold parts + 31 logs, Dataset011's ResEnc-L plans (patch 224 x 128 x 224 at
  0.65 x 0.40 x 0.65 mm), folds 0-4 leave one gold log out, fold 5 the official split (train the 31 logs, test the 21
  gold parts).
- Arms, all 1000 epochs, the same data and augmentation: b01 ResEnc-L + wood recipe; b02 ResEnc-L vanilla
  (DC+CE, oversample 0.33): what the recipe buys; b03 PrimusV2-M + wood recipe; b04 Primus-M + wood recipe
  (`architecture:` in training.yaml).
- Scoring (`wood-seg bench-eval`): Dice per class over the logs that have it, surface Dice 1 mm, clDice for
  crack/insect, insect detection F1, bootstrap intervals over logs, false positives on logs without the class.
  Score models and "model + labelling rules" separately; the rules alone lift the procedure to 0.784 mean Dice.
- Caveat for every number on fold 5: the 31 logs' labels were made with models trained on the gold logs.

## After the baselines, in order of expected value

1. More context along the log: the patch covers 51 mm along it, knots and cracks run for centimetres. A plans
   variant with a longer patch along the log at the same memory (MedNeXt-v2's 1.5x context gave +0.75 DSC).
2. Pretraining: in-domain MAE on all wood CTs (the 31 logs, the 32-log unlabeled pool and the gold parts) with nnssl,
   then fine-tune ResEnc-L (and Primus-M, which gains most). The OpenMind brain-MRI checkpoints are the cheap first
   try (150-epoch fine-tunes) but need nnU-Net master.
3. MedNeXt-v2 once its code is released in nnU-Net.
4. nnInteractive (already set up: `scripts/submit_nninteractive_server.sh`) for the review's remaining corrections,
   clicks instead of painting.
