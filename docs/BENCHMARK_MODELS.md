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

## Update 2026-11-08: what changed since October

Checked again before the benchmark runs. The October verdict holds (a ResEnc CNN inside nnU-Net is still the
strongest default at this data size); one new option moves to the top of the list.

| source | finding |
|---|---|
| Ulrich et al., *nnFoundation*, [arXiv 2609.26924](https://arxiv.org/abs/2609.26924) (22 Sep 2026, DKFZ) | 3D foundation models pretrained with nnssl on 2.1M CT/MRI/PET volumes, integrated into nnU-Net. Checkpoint [`MIC-DKFZ/nnFoundationCNN`](https://huggingface.co/MIC-DKFZ/nnFoundationCNN): ResEnc, 6 stages, 32-64-128-256-320-320, 102M parameters, CC BY-SA 4.0, z-score input, no resampling (model card, checked). That is the stage layout of Dataset011's ResEnc-L plan. From the paper's tables (read in the research pass, not re-checked): mean DSC over 34 segmentation datasets 0.715 vs 0.704 for the same network from scratch and 0.696 for default nnU-Net; about +3 DSC with 10 training cases; a 150-epoch fine-tune keeps about 99 % of the full result. Radiology only; nothing on thin structures. |
| nnU-Net [PyPI](https://pypi.org/project/nnunetv2/) / master | Newest release 2.8.1 (1 Jul 2026). Fine-tuning from nnssl checkpoints (`nnUNetv2_preprocess_like_nnssl`, `nnUNetv2_plan_like_dynamic`, `nnUNetv2_train_pretrained`) is still on master only. Master also changed the label tie-break when resampling (`seg_tiebreak`, now "nearest": the old rule eroded foreground) and saves `.safetensors`: train every arm of a comparison on the same commit. |
| nnU-Net `documentation/primus.md` | Mean DSC over 9 datasets: MedNeXt-L 81.72, PrimusV3-S 81.70, ResEnc-L 81.48, PrimusV2-M 81.43, default nnU-Net 80.73, Primus-M 79.08. |
| MedNeXt-v2 (nnU-Net issue #3022) | Still not released ("preparing the release", April 2026; no answer since). |
| Arora et al., *Does the Skeleton-Recall Loss Really Work?*, [arXiv 2508.11374](https://arxiv.org/abs/2508.11374) (Aug 2025) | Skeleton recall did not beat the baselines on tubular datasets; per the paper the recall gain comes with more false positives. Consistent with `e03_no_skel` sitting inside the noise band of the screen. |
| SAM 3 based medical models, VISTA3D, CT-FM, Mamba/xLSTM U-Nets | No independent result above a retrained ResEnc-L; VISTA3D and CT-FM are below default nnU-Net in nnFoundation's comparison. nnInteractive v2.5 (June 2026) weights are CC BY-NC-SA. |
| Wood CT | Forests 17:425 (2026) is 2-D CNNs at 1 x 1 x 10 mm; KnotSegNet3D (Wood Sci. Technol. 2026, spruce, binary knots, not read); Zenodo 17682667 has 56 spruce CTs without voxel labels. No public voxel-annotated 3-D log-CT dataset was found: the dataset paper's novelty claim holds. |

Revised order for the benchmark (ask before any GPU campaign, CLAUDE.md):

1. **b01** (ResEnc-L + wood recipe), fold 5 first. The question every later arm depends on: does a model trained on
   the 31 pipeline-labelled logs beat the teacher on the gold?
2. **A pretrained arm** (b05, to be added): b01 with the encoder from nnFoundationCNN, fine-tuned 150-300 epochs
   (about 11-22 GPU-h per fold at 259 s/epoch), in a separate venv on a pinned nnU-Net master commit, with a
   from-scratch control on the same commit. Keep this dataset's spacing (0.65 x 0.40 x 0.65 mm; cracks are 1-3 voxels)
   rather than resampling to the checkpoint's, and decide the normalisation explicitly (the plan uses
   CTNormalization, the checkpoint was pretrained on z-scored volumes).
3. **b02** (vanilla ResEnc-L): what the wood recipe buys. Skippable if GPU time is short.
4. A longer patch along the log at the same memory (section above).
5. One transformer baseline: PrimusV2-M (b03), or PrimusV3-S if the installed nnU-Net has it. Drop **b04** (Primus-M is
   below default nnU-Net on DKFZ's own table).
6. Not worth GPU time now: further loss terms (cbDice, clCE, Betti matching), Mamba/xLSTM/large-kernel U-Nets,
   SAM-family models as the segmentation network, MedNeXt-v2 until its code exists.

Score every model twice (`scripts/benchmark/score.sh`, 2026-11-12): against the final gold (labels_final_v5; v7 since the 2026-11-14 release), the
benchmark's number, and against the hand labels (data/raw/labels), which no labelling rule has touched. The final
gold passed the hand labels through the bark layer, crack redraw, background, void and reconcile steps that also
made the 31 logs, so its Bark, Healthy wood and crack width partly measure agreement with those rules (the
pipeline's bark scores 0.993 against it); Knot, Rot and Insect damage against the hand labels are the independent
check.

Report crack and insect with surface Dice and clDice next to Dice, and insect detection recall/precision (all from
`bench-eval`; voxel recall per class is derivable from the stored tp/fp/fn), with bootstrap intervals over the gold
logs: the expected architecture effects (about 1 DSC) are smaller than the fold spread.

## Update 2026-11-18: what to run on the round-6 labels

Checked again (web, 2026-11-18) and on the cluster.

| source | finding |
|---|---|
| nnFoundationCNN on the cluster | Checkpoint downloaded (`~/nnssl_models/MIC-DKFZ_nnFoundationCNN`, 410 MB). Its adaptation plan: ResEncL, pretraining without resampling, z-score input, pretraining and recommended downstream patch 192^3. With `-am default_nnunet` the dataset keeps its own spacing (0.65 x 0.40 x 0.65 mm), so the patch covers 125 x 77 x 125 mm: 1.5x the 51 mm along the log of the current plan. The pretrained arm therefore also tests the "more context along the log" item; the from-scratch control on the same plan separates the two. |
| nnU-Net master (`~/venvs/nnunet-master`, torch 2.14.1+cu130) | `nnUNetv2_preprocess_like_nnssl`, `nnUNetv2_train_pretrained` with `PretrainedTrainer_150ep/_300ep` (SGD, lr 1e-3, 50 warm-up epochs, batch 2, no deep supervision, plain DC+CE) and `--from_scratch` (same plan and trainer, lr 1e-2). GPU smoke test on an A100-40 (driver 620.70): AMP Conv3d steps as fast as the production env (torch 2.6.0), so no torch-2.9-style regression. |
| nnU-Net 2.9.0 on master, not on PyPI ([MOOSE PR #250](https://github.com/ENHANCE-PET/MOOSE/pull/250)) | A streaming predictor that reads a volume once and runs models on it: relevant to the whole-log prediction OOMs (CLAUDE.md). Not used yet; check before the next whole-log prediction campaign. |
| nnFoundation ([arXiv 2609.26924](https://arxiv.org/html/2609.26924v1), [model card](https://huggingface.co/MIC-DKFZ/nnFoundationCNN)) | Gains are largest with little data; 150-epoch fine-tunes keep 99 % of the 1000-epoch result. Known issue: `nnUNetv2_find_best_configuration` fails on plans made by `preprocess_like_nnssl` ([#3089](https://github.com/MIC-DKFZ/nnUNet/issues/3089)); we do not use it (fold 5 is scored by `bench-eval`). |
| MedNeXt-v2 ([arXiv 2512.17774](https://arxiv.org/abs/2512.17774v1)) | The paper says code and weights are in the nnU-Net repository; not found as a trainer in the installed master (2026-11-18). Still not runnable here. |
| KnotSegNet3D ([Wood Sci. Technol. 2026](https://link.springer.com/article/10.1007/s00226-026-01771-w)) | 3-D knot segmentation on 384 CT volumes of 24 Norway spruce trees (wet and dry), knots only. The closest 3-D log-CT work; no crack, rot, insect or bark classes. The oak dataset's claim (several defect classes, voxel labels, whole logs) holds. |
| Thin-structure losses ([TRACE, arXiv 2610.22210](https://arxiv.org/pdf/2610.22210); [Arora et al. 2025](https://arxiv.org/abs/2508.11374)) | Nothing new that beats a retrained nnU-Net on 3-D thin structures; skeleton recall's gain comes with false positives. The July 2026 grid here put six loss configurations inside 0.0057 of each other with a 0.0044 repeat floor. No further loss arms. |
| Noisy labels ([Adaptive Label Correction, arXiv 2503.12218](https://arxiv.org/abs/2503.12218); [self-cleansing, arXiv 2409.05024](https://arxiv.org/html/2409.05024)) | Label correction inside training (loss-based clean/noisy split, mean-teacher refinement) gives about 0.5-1.5 DSC on noisy sets. Here the label noise is handled outside training (rules, the author's pins); a model trained on the round-6 labels is the tool for finding what remains (disagreement maps), not a replacement. |

### The GPU plan (fold 5: train the 31 logs, test the 21 gold parts)

| arm | what | GPU | cost |
|---|---|---|---|
| b01 | ResEnc-L + wood recipe (weighted CE + Dice + skeleton recall, rare oversampling), production env | a100_40 | 1000 ep, ~62 h |
| b05 | ResEnc-L from nnFoundationCNN, `PretrainedTrainer_300ep`, 192^3 patch, z-score, plain DC+CE | a100_80 | 300 ep, ~22-26 h |
| b05c | the same network, plan and trainer `--from_scratch` | a100_80 | 1000 ep, ~70-85 h |
| b02 (if GPUs stay idle) | ResEnc-L vanilla (DC+CE, default oversampling): what the wood recipe buys | a100_40 | 1000 ep, ~40 h |

Order on master: `nnUNetv2_preprocess_like_nnssl`, then `nnUNetv2_extract_sampling_locations -d 12 -plans_name
<ptPlans...> -c 3d_fullres` (master samples foreground from a separate location store that `preprocess_like_nnssl` does
not write; without it the first batch fails with "contains neither a foreground sampling location store", as b05 and
b05c did on 2026-11-19), then `nnUNetv2_train_pretrained`. The extraction loads each whole log's segmentation: 4
workers ran out of 60 GB in 41 s, so it runs on `amd` (300 GB, `-np 6`, `~/bench/run/b05_locs.sh`).

Read-out: b05 vs b05c = pretraining; b05c vs b02 = the 192^3 patch with z-score input against 224 x 128 x 224 with
CT normalisation (context along the log); b01 vs b02 = the recipe. Score all of them with `scripts/benchmark/score.sh`
against the same gold (labels_final_v8) and the hand labels, with bootstrap intervals over the 5 gold logs: effects
under about 1 DSC are inside the interval and are reported as "no difference". Compare arms with `wood-seg
bench-compare BASE.json OTHER.json...`: the per-log differences (the same 5 logs, so a log's difficulty cancels) and
their paired bootstrap interval, not the two arms' intervals side by side.
