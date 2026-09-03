# Next round: what to run, in order

Derived from the literature survey in
[docs/thesis/dataset_paper/research_expansion.tex](thesis/dataset_paper/research_expansion.tex).
Ordering is by expected value per GPU-hour, not by novelty. Everything in stage 0 costs no
GPU time and changes what the existing results mean, so it comes first.

All array indices below are computed from the **current** line order of
[`experiments/experiments.txt`](../experiments/experiments.txt):

| idx | experiment | idx | experiment |
|----:|------------|----:|------------|
| 0 | `e01_plain_dcce` | 6 | `e07_copy_paste` |
| 1 | `e02_baseline` | 7 | `e08_no_mirror` |
| 2 | `e03_no_skel` | 8 | `e09_focal_tversky` |
| 3 | `e04_rare_w20` | 9 | `e10_copy_paste_v2` |
| 4 | `e05_boundary` | 10 | `e02b_baseline_repeat` |
| 5 | `e06_blob` | | |

`submit_lolo_campaign.sh` decomposes `SLURM_ARRAY_TASK_ID` as `(idx * NFOLDS) + fold`, so
with `NFOLDS=5` experiment `idx` occupies indices `5*idx .. 5*idx+4`. **Append new
experiments only** — inserting a line silently remaps every index below it.

## Measured per-epoch times (from `slurm_logs/`, mean of last 30 epochs)

These set the walltimes below. Read them before submitting anything at 1000 epochs.

| experiment | s/epoch | 250 ep | 1000 ep | fits 72 h? |
|---|---:|---:|---:|---|
| `e01_plain_dcce` | 145 | 10.1 h | **40.4 h** | yes |
| `e03_no_skel` | 145 | 10.1 h | 40.3 h | yes |
| `e02_baseline` | 223 | 15.5 h | **61.9 h** | yes, tight |
| `e07_copy_paste` | 227 | 15.8 h | 63.2 h | yes, tight |
| `e06_blob` | 269–376 | 18.7–26.1 h | **74.8–104.5 h** | **NO** |
| `e05_boundary` | 523 | 36.3 h | 145.2 h | **NO** |

The two `e06_blob` runs measured 269 and 376 s/epoch on the *same* GPU model
(A100-PCIE-40GB), so budget from the slower figure. The `gpu` partition cap is 7 days
(168 h), so a 1000-epoch blob run fits the partition but **not** the 72 h the campaign
script requests by default — pass `--time` explicitly.

---

## Stage 0 — no GPU, run these first

Nothing here trains a model, so the 0.0044 noise floor does not apply to any of it. Three
of the four change what the numbers in the paper *mean*.

Use the `cpu` partition (7-day cap, ~63 GB) for ordinary CPU work. For anything that needs
a distance transform over a **whole log** rather than a chunk, use `amd`: its MI210 is
unusable with this project's CUDA-only PyTorch, but its ~500 GB of host RAM and its CPUs are
perfectly usable for a CPU-only job, subject to the hard 4 h cap.

**0a. Fix the unannotated pool before anything touches it.** `DUB_1.zip` and `DUB_3.zip` are
logs that are already densely annotated. Case-id de-duplication in `prepare` cannot catch
this, because gold cases are named `dub_1_part0..part4` while the pseudo copy would be named
`dub_1`. Left in place, a student trained on gold + pseudo gets those two logs twice, and the
leave-one-log-out fold holding out `dub_1` has that log back in training through the pseudo
copy — validation leakage, not just wasted compute.

```bash
mkdir -p data/raw/unlabeled_excluded
git mv data/raw/unlabeled/DUB_1.zip data/raw/unlabeled_excluded/ 2>/dev/null || \
  mv data/raw/unlabeled/DUB_1.zip data/raw/unlabeled_excluded/
mv data/raw/unlabeled/DUB_3.zip data/raw/unlabeled_excluded/
ls data/raw/unlabeled | wc -l    # expect 32, not 34
```

The genuinely unannotated pool is **32** logs. With `DUB_7`, `DUB_33` and `DUB_38` absent
from the working copy, 5 + 32 + 3 = 40, which reconciles with the collection size.

**0b. Per-component re-scoring — the gate on the whole instance-aware line of work.**
Implement Voronoi-partitioned per-component Dice (`jaus2025ccmetrics`) next to
`dice_iou_per_class` in [metrics.py](../src/wood_seg/evaluation/metrics.py). The machinery is
already there: `_symmetric_surface_distances` imports `distance_transform_edt` and already
crops to the tight bounding box of `(a|b)`, which is what makes per-component evaluation
affordable. Run it **per chunk**, not per log.

```bash
sbatch --partition=cpu --time=04:00:00 --mem=48G --cpus-per-task=8 \
  --job-name=cc-metrics --output=slurm_logs/%x_%j.log \
  --wrap "poetry run python scripts/collect_results.py --folds 5 --csv campaign_cc.csv"
```

Pre-register the decisive prediction: the CC-Dice-minus-voxel-Dice gap is larger for insect
damage and rot than for knot and bark, and exceeds 0.05 for those two. **The negative result
is the important one** — if the gap is under 0.02 for every class, the rare classes in these
five logs are single large regions rather than many small ones, and stages 2b and 2c should
not be run at all. First re-score `e02b_baseline_repeat` to get a CC-Dice repeat spread; the
0.0044 floor is a *voxel*-Dice floor and does not transfer.

**0c. Empty-reference convention.** Insect damage is absent from two of five logs, those
cases currently return `NaN` and are dropped, and nothing penalises insect damage
hallucinated on a log that has none (`ostmeier2023use`). Replace the NaN drop with explicit
handling: predicted voxel count, predicted component count, and volumetric similarity.

The single decisive number: **on the two logs with no insect damage, how many insect voxels
and components does the model predict?** Anything non-zero proves the reported 0.545 is a
mean over three logs. The table cell becomes
`insect damage 0.545 (n = 3 of 5 logs; 2 empty-reference logs scored separately)`.

**0d. The geometric Dice floor.** Replicate the model-independent perturbation protocol
(`haentze2025sex`): dilate and erode each ground-truth class by exactly one voxel and pass
the result through `evaluate_pair` as if it were a prediction — separately for an in-plane
structuring element, an along-log element, and an isotropic one. Report physical shell
thickness alongside each, since spacing is finer along the log (0.400–0.478 mm) than across
it (0.578–0.766 mm), making one in-plane voxel a 1.4–1.9× larger physical error.

Expected: the one-voxel penalty for insect damage exceeds that for healthy wood by tens of
Dice points, which establishes that knot 0.695 vs insect 0.545 is not a like-for-like
comparison. Report it beside Dice and **never subtract it from Dice**.

**0e. Confidence intervals and rank stability.** Bootstrap over the 5 logs for mean
foreground Dice and each per-class Dice, and report a parametric SEM alongside
(`eljurdi2025confidence` finds the two agree reasonably). Then a challengeR-style
bootstrap-rank analysis (`wiesenfarth2021methods`): 1000 resamples, re-rank within each,
report each configuration's rank distribution and Kendall's τ. Predicted outcome: τ low and
rank intervals fully overlapping. Print both limits together — the predicted CI half-width
of roughly ±0.06–0.09 on mean foreground Dice, and the floor that `compare_experiments.py`
already documents, namely that exact two-sided Wilcoxon on 5 paired folds cannot go below
p = 0.0625.

**0f. Document `batch_dice`.** `grep -rn batch_dice` over this repository returns nothing and
no `nnUNetPlans.json` is checked in, so whether the Dice denominator is pooled across the
batch — a load-bearing choice for a class at 0.0072 % prevalence — is inherited silently.

```bash
cat $WOODSEG_DATA_ROOT/nnUNet_preprocessed/Dataset002_WoodDefects/nnUNetResEncUNetLPlans.json \
  | python -m json.tool | grep -A3 -E 'batch_dice|patch_size|spacing'
```

Record `batch_dice`, `patch_size`, `target_spacing`, and whether the anisotropy branch fired,
in the paper's methods. The last of those is what licenses declining the anisotropic-architecture
literature (`li2023instance`, `dong2022mnet`) with evidence: the measured ratio of ~1.2–1.9 is
below nnU-Net's own threshold of 3.

**0g. Annotator agreement — the most informative measurement available.** Pre-register a
sub-volume selection by a fixed mechanical rule (e.g. the three largest connected components
of each class per log), commit it to the repo *before* looking at any prediction, then have
Filip Edlund re-annotate blind, or the same annotator re-annotate after ≥4 weeks. Score per
class with `evaluate_pair`.

Agreement on rot near the model's own 0.611 would mean the model is already at the annotation
ceiling and the whole loss screen was chasing annotation noise (`kofler2023peak`). Agreement
above ~0.85 means real headroom and the screen's failure needs a different explanation. Both
outcomes are decisive.

---

## Stage 1 — two runs that must precede any new comparison

**1a. Re-measure the corrected instance-aware term.** `e06_blob`'s 0.7876 was produced by the
pre-fix denominator. Commit `ce2ee73` changed it, and the docstring in
[losses.py](../src/wood_seg/training/losses.py) records why: the old whole-patch denominator
made a perfect prediction score `(N-1)/(N+1)` instead of 0, and past roughly
`2*size/smooth` components an *empty* prediction scored better than a perfect one, at which
point the gradient inside a true instance changes sign. `smooth` also moved from 1.0 to 1e-5.
**The screening value is not reproducible with current code and cannot be a baseline.**

```bash
DATASET_ID=2 NFOLDS=5 sbatch --array=25-29 scripts/submit_lolo_campaign.sh
```

A plausible and important negative: most of the apparent +0.037 was an artefact.

**1b. The schedule confound.** The screen ran 250 epochs against the framework default of
1000. `wald2025openmind` reports that extending from-scratch ResEnc-L training from 150 to
1000 epochs moved a 12-task average from 68.44 to 70.47 DSC (+2.03) — larger than what any of
their eight self-supervised pretext tasks bought over the short baseline, and ~4× this
project's noise floor. Half the screen's conclusions sit under a confound bigger than the
0.0057 spread they were resolving. This needs **no new code**: `configs/training.yaml`
already carries `num_epochs: 1000`.

```bash
mkdir -p experiments/e11_blob_1000ep
cp experiments/e06_blob/loss.yaml experiments/e11_blob_1000ep/loss.yaml
sed 's/^num_epochs:.*/num_epochs: 1000/' experiments/e06_blob/training.yaml \
  > experiments/e11_blob_1000ep/training.yaml 2>/dev/null || \
  sed 's/^num_epochs:.*/num_epochs: 1000/' configs/training.yaml \
  > experiments/e11_blob_1000ep/training.yaml

mkdir -p experiments/e12_plain_1000ep
cp experiments/e01_plain_dcce/loss.yaml experiments/e12_plain_1000ep/loss.yaml
sed 's/^num_epochs:.*/num_epochs: 1000/' experiments/e01_plain_dcce/training.yaml \
  > experiments/e12_plain_1000ep/training.yaml

printf 'e11_blob_1000ep\ne12_plain_1000ep\n' >> experiments/experiments.txt
grep -vE '^\s*(#|$)' experiments/experiments.txt | nl -v0   # confirm idx 11 and 12
```

`e11` is idx 11 → indices 55–59; `e12` is idx 12 → 60–64. The blob arm needs the walltime
override; the plain arm fits the default.

```bash
DATASET_ID=2 NFOLDS=5 sbatch --time=140:00:00 --array=55-59%2 scripts/submit_lolo_campaign.sh
DATASET_ID=2 NFOLDS=5 sbatch --array=60-64%3 scripts/submit_lolo_campaign.sh
```

Report as a **paired per-fold table, never a difference of means** — the 0.1362 fold spread
is 31× the noise floor and will swamp any mean comparison at n = 5. Positive result: the
paired 250-vs-1000 delta exceeds 0.0044 on ≥3 of 5 folds for at least one config. If it does,
no loss-function ranking from the screen is safe — a publishable methodological finding that
cost zero new code.

---

## Stage 2 — new objectives, gated on stage 0b

Run these only if 0b shows the rare classes really are multi-component.

**2a. Multiple-instance detection term — best expected value per line of code.** From
`luu2026catmil`: a ~15-line term that scatter-maxes the softmax over each target connected
component and returns `mean(-log(s_k + eps))`. Reuse `BlobLoss`'s existing component
machinery (one `scipy` `cc_label` per case/class, `index_add_`/`bincount` on the GPU). No
distance transform, negligible cost, safe at `every_n_steps: 1`. Add the small-component
filter as a **sixth** postprocessing rule, thresholded in **physical volume** — at
0.578×0.578×0.400 mm, 5 voxels ≈ 0.67 mm³, so use ~1 mm³.

Do **not** screen on Dice: their own Dice gain is +0.0038, below the noise floor. Screen on
(a) missed ground-truth component count for insect damage and rot, targeting ≥30 % drop on
≥4 of 5 folds paired (theirs halved, 4.95 → 2.57), and (b) lesion-wise F1 *after* the volume
filter must not fall below the reference. Theirs fell 0.843 → 0.757 before filtering and
recovered to 0.8415 after; if it does not recover here, the term is net-negative for the
Slicer workflow because the annotator has to erase the spray.

**2b. Calibrated Dice for a recall-biased starting mask.** From `yeung2023dscplusplus`: raise
the FP and FN sums in the Dice denominator to γ = 2. Their DRIVE NLL improved 0.204 → 0.041
and Brier 0.031 → 0.024 (both p < 1e-6) while Dice was statistically unchanged (0.804 →
0.808). Screen on per-class NLL and Brier, and on a threshold sweep over 0.3–0.7 (the range
they actually validated — the wider [0.05, 0.95] claim is an overstatement). Positive result:
the calibrated model spans an insect-damage recall range > 0.15 while its mean foreground
Dice stays within 0.0044 of its own argmax value, and the reference curve is flat.

Today a recall-biased mask is not obtainable at all, so this is a qualitative unlock rather
than a delta — and it is the precondition for any confidence-gated use of the unannotated
logs. Check on **one fold first**: with 108,433 insect voxels the FN sum is already tiny, and
raising a tiny number to a power makes it tinier, which could weaken exactly the gradient
that matters.

**Do not** port the ICI/false-instance family (`rachmadi2024ici`): their measured
2.19 s/batch against 0.26 for Dice is an 8.4× penalty, and a boundary term was already
rejected here at 2.3×. Instead test for free whether the two rules such a term would replace
are load-bearing at all, by comparing predicted component counts with and without
`apply_crack_to_background_rule` and `apply_enclosed_to_defect_rule`.

---

## Stage 3 — the unannotated logs, gated on the export fix

**3a. Fix the export path first — this blocks everything else.** Thirteen of thirty-three
volumes died in nnU-Net's resample/export step. A full-resolution 7-class float32
probability array for a large log is on the order of tens of GB, which by itself explains it.
Apply the two principles from `li2026memory` — tile the *operator*, not the volume, and
recompute rather than cache: resample and argmax **per class and per tile**, streaming into a
memory-mapped output, instead of materialising the full array. Keep `--nps 1 --npp 1`.

Mandatory correctness gate before the batch, because a bug here corrupts labels silently
rather than crashing:

```bash
# control: a volume that currently exports successfully must come back label-identical
sbatch --partition=gpu --gres=gpu:a100_40:1 --time=02:00:00 --mem=62G \
  --job-name=export-control --output=slurm_logs/%x_%j.log --wrap \
  "poetry run wood-seg predict --input data/raw/unlabeled/DUB_10.zip \
     --output /tmp/export_control --experiment e06_blob --fold 0 --nps 1 --npp 1"
```

Assert Dice ≥ 0.999 against the existing export and log peak RSS. Then re-run the 13 that
failed. Pass criteria: label-identical control, peak host RSS under ~45 GB, all 13 complete.

**3b. Partial-label supervision — the fix for dense pseudo-labels.** The project's own
diagnosis is right: at 0.0072 % prevalence the teacher's errors are almost all misses, and a
dense mask records every miss as confident background, teaching the student the defect is
absent. `ulrich2023multitalent` computes the loss only over classes actually annotated in the
case, and never treats unlabelled voxels as background. Extend the compound loss to take a
per-case class-validity vector: zero the terms for invalid classes, **renormalise the
inverse-frequency CE weights over the valid subset only**, and route unreviewed regions to
nnU-Net's ignore label. The Slicer round-trip then writes that vector automatically from
whichever segments Filip actually touched.

This is a **plumbing-correctness experiment first**, not a Dice experiment:

```bash
# Step 1 (CPU, minutes): the loss and its GRADIENT with classes 3 and 6 marked invalid
# must be numerically identical to the same loss on the corresponding 5-class problem,
# and the CE weights must renormalise over the valid subset only.
poetry run pytest tests/test_losses.py -k partial_label -q

# Step 2 (1 fold, 1 A100): all 7 classes marked valid on all 5 logs. The pass condition
# is a NO-OP -- paired delta within +/-0.0044 of the reference. A larger change proves
# the normalisation is wrong, not that the method works.
DATASET_ID=2 NFOLDS=5 sbatch --array=65 scripts/submit_lolo_campaign.sh
```

Step 1 is exactly the check that was skipped for the blob-loss denominator, which is why the
best screen result is currently unquotable. Do not repeat that.

**3c. Uncertainty as an ignore label and as annotator triage.** From `wang2019aleatoric`: emit
TTA variance alongside the argmax, write the ignore label where variance is high instead of
background, and export the variance map as a second Slicer volume so Filip's attention goes
to uncertain regions first.

Calibration check first, no training required — on the 5 annotated logs under
leave-one-log-out, what fraction of **false-negative** rare-class voxels fall above the ignore
threshold? Positive: > 50 % of missed rare voxels flagged uncertain rather than confidently
background. The honest caveat: if all eight mirror views miss a gallery identically the
variance is zero and the ignore label never fires — precisely where it is needed. Combine
view variance with **cross-fold disagreement** between different models, and never write
confident background for a rare class inside the wood mask.

**3d. Coarse supervised pretraining — cheapest use of the 32 logs.** `li2024supervised`
reports that supervised pretraining on a modest annotated set transfers about as well as
self-supervised pretraining on far more unannotated data, at a fraction of the compute (their
21 volumes / 672 masks / 40 GPU-h against 5,050 volumes / 1,152 GPU-h — the authors call this
"preliminary", so quote no delta). Here the annotation is already free: the existing
largest-wood-component rule plus morphological opening gives a reliable coarse 3-class mask
(background / wood interior / bark) covering 0.9563 of all voxels. It is strictly safer than
dense 7-class pseudo-labels because the rarest class never appears in the pretraining target,
so no teacher miss is ever recorded as background.

```bash
# transfer plans FIRST so patch size, topology and CT normalisation match Dataset002.
# nnU-Net's docs are explicit that clip values, mean and std all transfer.
nnUNetv2_move_plans_between_datasets -s 2 -t 3 \
  -sp nnUNetResEncUNetLPlans -tp nnUNetResEncUNetLPlans
# then diff the fingerprints before training anything
diff <(python -m json.tool $WOODSEG_DATA_ROOT/nnUNet_preprocessed/Dataset002_WoodDefects/dataset_fingerprint.json) \
     <(python -m json.tool $WOODSEG_DATA_ROOT/nnUNet_preprocessed/Dataset003_WoodCoarse/dataset_fingerprint.json)
```

**Audit all 32 generated masks in Slicer before pretraining.** The dominant risk is
correlated rather than random error: a rule-generated label bakes a systematic rule failure
into the encoder as *consistent* error, which is far harder to detect than noise. The export
path already exists, so this is cheap.

Primary endpoint should be the **per-fold standard deviation and the best-vs-worst fold
spread** (currently 0.1362), not the mean. A halved fold spread with a flat mean is a larger
and more valuable result for a dataset paper than +0.005 on the mean, and it is exactly what
a pretrained encoder should buy. Secondary: bark Dice, where the coarse task actually teaches
something, and epochs-to-plateau.

Note `prepare.py` derives every case id from a **label** file and requires `labelsTr`, so a
label-free staging branch is genuinely new code, not a flag.

---

## Deliberately not run, and why

- **A transformer arm.** `wald2025primus` claims parity with ResEnc-L across nine datasets —
  the authors' own conclusion, from the same group, in the same framework. Parity on nine
  datasets of hundreds of cases cannot produce a resolvable difference at 5 logs, and
  transformers are the family most sensitive to training-set size, so any result here would
  measure data scale. Keep ResEnc-L; decline in related work.
- **An anisotropy-specific architecture.** Measured ratio ~1.2–1.9, below nnU-Net's threshold
  of 3, so the planner's anisotropy branch does not fire (see 0f).
- **SO(3)-steerable convolutions.** 1.7× memory and 1.3× epoch time for a benefit the authors
  could not demonstrate at 7 training volumes, where their equivariant model came in 0.01
  *below* nnU-Net. Take the free half instead: widen rotation about the longitudinal axis to
  the full circle, since a log has no canonical rotational pose, and evaluate on **fold
  variance**, not the mean — the closest prior intervention (mirroring) moved the mean 0.0009.
- **A seed study.** Measured seed spread 0.0044 against a 0.1362 fold spread; seed variance is
  decisively the smaller source and `akesson2024random` shows the significance test would not
  settle it anyway.
- **A general-CT foundation encoder.** `pai2025vision` has no nnU-Net integration path, no
  few-label segmentation evidence, and its own repository concedes nnU-Net did better through
  multi-fold ensembling. `wu2026large`'s released checkpoint is a plain rather than
  residual-encoder network, and an architecture-matched reimplementation of its pretext gets
  68.50 against a from-scratch 68.44.
- **Contrastive pretext tasks**, if an in-domain pretraining arm is ever run. Two independent
  grounds: `wolf2023self` on robustness to label reduction, and the architecture-matched
  ResEnc-L column of `wald2025openmind` where all three contrastive pretexts land at or below
  the from-scratch baseline. Plus 32 logs of one species from one scanner supply almost no
  negative-pair diversity. Use a masked-reconstruction pretext (`wald2025revisiting` has the
  CNN-native recipe) and make epochs-to-plateau the primary endpoint (`chen2023masked`
  reports 1.40× convergence acceleration, an effect that does not have to fight the noise
  floor). Expect +0.006 to +0.019 Dice at this corpus size (`gu2025self`), i.e. 1.4–4.3× the
  noise floor but 7–22× smaller than the fold spread.
- **Target-set self-pretraining**, for now. Under leave-one-log-out it costs 5 pretraining
  runs (one per fold) because a shared checkpoint would carry the held-out log into the
  encoder — the same leak class as the instance bank that leaked from validation sub-volumes.
  Pretraining on the unannotated logs costs 1 run for all 5 folds.

## Still to survey

Four of the twelve research angles were swept but not verified, so they are absent from the
survey rather than cited from unverified material: semi-supervised learning under extreme
imbalance, generative augmentation (diffusion lesion inpainting vs copy-paste), the
interactive-annotation loop, and related wood/industrial CT work — the last of which also
carries the check on whether the dataset's novelty claim still holds. A twelfth angle,
uncertainty-based triage, did not run at all.
