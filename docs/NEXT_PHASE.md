# Next phase: from a labelled dataset to results

Plan written 2026-11-20, when the labels were close to final: release 2026-11-20 (round 7, 1,451 drawings) and
gold v9. It replaces [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md), which was written for 5 labelled logs and an
unlabelled pool that no longer exists. It builds on [BENCHMARK_MODELS.md](BENCHMARK_MODELS.md) on branch
`tidy-2026-11`. The literature behind it was surveyed on 2026-11-20 (references at the end, each marked as
checked against the source or not). Re-check every reference before citing it in a paper.

## Status, 2026-11-21

- **Decisions made by the author.** Inner bark stays per log, with a convention mask and a 4.5 mm Bark tolerance in
  the evaluation. The bark/wood seam stays per log as drawn, with a mask. ČZU has permitted publication under
  CC BY 4.0.
- **Items 1-6 of phase 0 are implemented** on branch `dataset-v1` (`scripts/release_v1/README.md`): point audit,
  conventions, insect split, metadata, package and Croissant, baselines.
- **1.1 is answered (official split, gold v9, 5 test logs).** b05 (pretrained, 300 epochs), b05c (same network from
  scratch, 1,000 epochs) and b02 (plain ResEnc-L) lie within 0.005 mean Dice of each other: no claimable effect of
  pretraining, of the 192³ patch, or of the normalisation. Training on the 31 labelled logs instead of the gold logs
  gives +0.096, better on all 5 logs.
  - **Consequence:** the labels are the lever. Use the pretrained 300-epoch recipe (12 h, about 3× cheaper) as the
    workhorse for 1.4-1.6.
  - **b01 (the wood recipe):** +0.001 over b02 against gold v9, so no effect. Every architecture and training change sits inside 0.005.
  - **Against the hand labels:** the earlier student d11 scores higher overall (0.783 against about 0.745), because it was trained with the CVAT style (bark inner edge, crack width, no galleries at the cambium). On the classes where the hand labels are independent, the new arms win on knot (0.83 against 0.81) and rot (0.76 against 0.73) but lose on the detection of galleries in the wood (F1 about 0.77 against 0.86). That last point is worth a look in 1.8.
  - **Diagnosed (2026-11-21):** the whole gap is dub_37, where the hand labels hold 29 wood galleries. In gold v9,
    70 % of dub_37's hand insect voxels are Crack (52,880 of 75,781; 30 of 50 hand galleries are mostly Crack).
    The cause is the insect/crack "one object" rule (Crack when the joined object runs at least 15 mm along the
    log, the author's choice of 2026-10-25). The new models learned it; d11 never saw it. It is a convention
    question for the author, not a model weakness: should the gold keep the hand annotators' insect as Insect,
    as round 6 did for the author's own insect keeps on the logs?

- **Phase 1 started (2026-11-22, the author's go).**
  - **Disk:** the cluster home has a 500 GB quota. Dataset011's preprocessed data and the Zenodo tars were deleted to
    make room (both can be rebuilt).
  - **Cross-validation and scaling** run on Dataset012 (the labels of release 2026-11-18, 0.25 % different from
    2026-11-20) with folds 6-15 added; folds 0-5 are unchanged.
  - **The label-quality ablation** uses Dataset014, the labels of 2026-10-13.
  - **Gold v10** keeps the hand annotators' insect (`final-gold --spare-hand-insect`).
- **2.1 started.** `analysis/pith.py` finds the pith line by gradient voting; `analysis/knots.py` splits knots
  outside a 20 mm pith core and measures them across their own axis. `scripts/release_v1/knot_table.py` runs it.
  - **On DUB_10/15/27:** 17/123/80 knots; most are 5-20 mm across; the largest are 48-105 mm.
  - **Open:** the outermost diameter, and whether the many small pieces are pin knots or label fragments.

## The path in one screen

The next phase has three deliverables and one optional one:

1. **Dataset v1.0, published with an honest measure of label quality.** This is the VýLeT deliverable for
   Christmas.
2. **A benchmark, plus a model trained on all the data.** It shows what each lever buys (pretraining, context,
   label quality, more logs), with statistics that 5 test logs can support.
3. **One result that turns voxels into a sawmill decision.**
   - Defect-level measurements: knot diameters, counts per metre, shakes, rot.
   - The quantities EN 1316-1 grades on. The scans are 0.6 m sections, so this is not a true log grade.
   - What an industrial scanner's resolution can still see.
   - Optionally, virtual sawing.
4. *(Optional)* A methods paper on the labelling process ("sparse drawings compiled into rules").

| phase | when | what | GPU | your time |
|---|---|---|---|---|
| 0. Freeze v1.0 | now → ~1 Dec | decide 2 conventions, blind point audit, licence and permission, packaging | 0 | ~2 h |
| 1. Benchmark and model | now → ~15 Dec | finish arms, cross-validation over 31 logs, scaling curve, label-quality ablation, streaming inference | ~130–170 GPU-h | reading results |
| 2. Voxels to decisions | Dec → Feb | per-defect measurements, EN 1316-1 grading, industrial resolution, (virtual sawing) | ~50 GPU-h | ~1 h of clicks per knot attribute |
| 3. Papers and thesis | Dec → spring | Zenodo + arXiv by Christmas, Scientific Data in January, applied paper in spring | – | writing |

The two findings that shape the plan:

- **The labels, not the losses, are what moves results.** Six loss configurations scored within 0.006 of each
  other. A model trained on the 31 relabelled logs gained about 0.09 against the gold and set the best knot and
  rot scores ever against your hand labels.
- **Every current score is partly circular.** The rules that made the training labels also made the gold. The
  voting models were trained on the gold logs. The bark and seam conventions differ from log to log. The next
  phase must add measurements that the pipeline did not produce.

---

## 1. What the earlier work established

| # | finding | evidence | what it means now |
|---|---|---|---|
| 1 | Loss and augmentation choices do not separate at this data size | July screen: 6 configurations within 0.0057; a repeat of one moved 0.0044; best vs worst fold 0.136. Rescored 2026-11-19 against gold v8: all 12 old configurations 0.672–0.683 | No more loss arms. Skeleton recall also failed an independent re-test (Arora et al. 2025). |
| 2 | Data and labels move results | Self-training: 0.666 → 0.703. b05 (nnFoundationCNN fine-tune on the 31 logs, 300 epochs, 12 h): mean 0.776 vs 0.687 (d11) against gold v8, ahead on all 5 logs | Spend effort on label quality, data quantity and pretraining, not architectures. |
| 3 | Against your hand labels, b05 is best where the hand labels are independent | Hand labels: knot 0.822 (d11 0.812), rot 0.758 (0.726). Bark 0.734 (d11 0.866) and insect precision 0.13 (d11 0.79), because the hand annotators did not mark inner bark or galleries at the cambium | Always score twice. For knot and rot, the hand labels are the honest number. |
| 4 | The gold is not independent of the pipeline | Gold v8/v9 = hand labels passed through the same bark, crack, void and reconcile rules. The pipeline's bark scores 0.993 against it. The voting models (d2, d11) were trained on the gold logs, so the 31 logs carry the gold annotators' style | Benchmark "fold 5" (train on 31 logs, test on gold) has style leakage. Section 3 adds three independent checks. |
| 5 | Some conventions differ per log | Inner bark 1.75–4.5 mm deeper on 8 logs, at the first grey step on the others and in gold (4 of 5). The bark–wood seam is Insect on 5 logs, Crack on 2, Background elsewhere. The stripe rulings cover 4 logs | No model can learn a per-log convention from the CT. Harmonise these or tolerate them in the metric before the freeze (0.1). |
| 6 | Insect damage is the weak class, partly by definition | Dice 0.44 vs gold; detection F1 0.48 (recall 0.42, precision 0.57) over 952 gold galleries; 0.08 % of the wood | Report it with detection metrics. Split "galleries at the cambium" from "galleries in the wood" in the evaluation (1.3). |
| 7 | Whole-log inference ran out of memory in the past | In September, 11 of 33 volumes ran out of host memory in nnU-Net's export step (2 more were truncated archives). A chunked predictor exists (`inference/chunked_predict.py`) | nnU-Net 2.9's streaming predictor fixes this at the source (1.7). The cluster's Python is 3.12, so it can be installed. |
| 8 | Labelling effort was small | 1,451 drawings over 15 sittings, about 9 h of drawing time from their timestamps (a lower bound: time spent looking is not counted), plus 1,004 component decisions in October. 94.8 % of the 16,398 pin records hold | A strong number for the methods story (Phase 4), once rule-development time is counted honestly too. |
| 9 | Agent annotation was expensive and timid | Claude CLI: 84 % agreement when it committed, but it committed on only 43 % of items, and one test used up a week of one subscription | Not part of the next phase. |

Dataset size (release 2026-11-18): 31 whole logs with 1,159 L of material. Of that: healthy wood 86.7 %, bark 10.5 %,
knot 2.0 %, crack 0.57 %, rot 0.18 %, insect 0.08 %. Every class is present on 29–31 of the logs. The gold is
21 parts from 5 logs, 149 L. All CT plus labels is about 25–30 GB, so one Zenodo record (50 GB) holds it.

**The "logs" are short sections.**
- **Size:** 0.49–0.72 m long (median 0.63 m, about 19 m in total), about 32 cm across.
- **Voxels:** 0.58–0.83 mm in-plane and 0.40–0.74 mm along the log, which varies by log.
- **Consequence:** this decides what Phase 2 can claim. EN 1316-1 grades whole sawlogs of at least 2–3 m, with
  limits such as "one knot per 3 m". Sawing a 0.6 m section gives short boards.
- **Open question:** if several sections come from the same tree, every split must hold out by *tree*, not by
  log. Otherwise the knot pattern and wood of a held-out log are partly in training (decision 8).

## 2. What the literature says now (November 2026)

**The novelty claim must be reworded.**
- **TreeTrace_spruce** (Longuetaud et al. 2023) is public under Etalab 2.0: 100 whole spruce logs from a
  MiCROTEC CT.Log, each with a 7-class label volume (bark, sapwood, heartwood, pith, sound knot, dead knot).
  The labels come from the scanner's commercial software and were not validated. They have no rot, crack or
  insect classes, and slices are 5 mm apart.
- **Other close work:**
  - Seibold et al. 2022: spruce sections; decay labels on 2-D patches are on figshare.
  - KnotSegNet3D 2026: spruce, binary knots, Dice 0.90, not public.
  - Gergel' et al. 2026: oak, but 2-D at 1×1×10 mm, not public.
  - The Swedish Stem Bank's knot labels: not public.
- **Nobody has published deep-learning segmentation of cracks or insect galleries in log CT.**
- **Defensible wording:** *the first public, expert-checked, voxel-level multi-class 3-D CT dataset of logs that
  includes internal defects (rot, cracks, insect galleries); the first for a hardwood; at sub-millimetre
  resolution (0.65×0.4 mm against ≥1.1×5 mm).* Cite TreeTrace explicitly as the nearest dataset.

**Industry and value.**
- **The scanner:** MiCROTEC CT Log is effectively the only industrial log CT. It scans at 120–180 m/min with
  voxels of about 1×1×10 mm, and publishes no accuracy figures for oak.
- **The closest data:** the Slovak CT.LOG collection (Vacek et al. 2024) has 91 logs, oak included, at
  1×1×10 mm, with no defect segmentation.
- **Value gains from CT-informed log rotation:**
  - Softwood: about 13 % against horns-down sawing (Berglund et al. 2013), but only 1.3–2.2 % with a realistic
    6° rotation error (Fredriksson et al. 2014).
  - Hardwood: red oak 15–20 % over the mean of all rotations (Chang et al. 2005, 7 logs); white oak 60 % against
    the real mill's recovery (Chang & Gazo 2009); beech up to 24 % (Stängle et al. 2015).
- **What matters for value:** knot *diameter* accuracy. Errors of 6 mm in diameter plus 10 mm in the dead-knot
  border cost 6.5 % of value; cutting the diameter error to 3 mm brings the loss down to 1.7 %
  (Grundberg 1999, cited by Johansson 2013).
- **Published knot-measurement accuracy to compare against:**
  - Johansson et al. 2013: 94 % / 88 % of knots found, diameter error SD 4.6 / 5.1 mm.
  - Longuetaud et al. 2012: 85 % found, R² 0.87 for diameter.
  - Roussel et al. 2014: diameter RMSE 3.37 mm.

**Oak grading standards.**
- **EN 1316-1 (round oak and beech):** classes A–D. They are set by sound and unsound knots per length at
  2/3/4/6/10 cm size limits, measured on the knot's short axis, plus sweep, shakes, rot and insect damage.
- **EN 975-1 (sawn oak):** board faces graded by knot size, 12/25/40/70 mm. The limits come from a trade
  guide, not the standard.
- **What CT can and cannot show:** most of these criteria are computable from 3-D labels. Colour, spiral grain
  and drying checks are not.
- **Gap:** no one has graded oak to these standards from CT.

**Methods.**
- **Medical pretraining (nnFoundation):** on non-medical data it added +0.4 to +2.3 Dice in a CNN and was never
  worse (its supplement, 7.2).
- **In-domain self-supervised pretraining on tens of volumes:** no evidence for CNNs.
- **Label quality vs quantity:** quality matters most for small datasets (Jaus et al., MICCAI 2026). Networks
  tolerate unbiased label noise but not biased noise, and rule-made labels are biased (Vorontsov & Kadoury 2021).
- **Boundaries suffer first:** AI-assisted labels kept Dice but lost surface accuracy (NSD) in AbdomenAtlas-8K.
- **Faster training:** Progressive Growing of Patch Size (PGPS, now in nnU-Net master) reaches the same Dice in
  44 % of the training time.
- **Whole-log inference:** nnU-Net 2.9's streaming predictor never holds the full probability array in memory.
- **Scaling curves:** fitted as D(n) = D_max − (D_max − D_0)·e^(−kn) on nested subsets (Gottlich et al. 2023;
  the nnFoundation low-data protocol).
- **Label-error detection:** a per-component meta-classifier found real errors in 58 % of its top 200 flags
  (Rottmann & Reese).

**Evaluation with 5 test logs.**
- An exact paired test on 5 logs cannot go below p = 0.0625.
- Use per-log paired differences with a bootstrap over logs, then over parts within logs.
- Pre-register a claim rule: an effect counts only if it is at least 0.01 mean Dice (2.5× the repeat noise)
  **and** has the same sign on at least 4 of 5 logs.
- For per-component scores, use CC-Metrics and panoptica.
- Report NSD with a stated tolerance next to Dice (Metrics Reloaded).

**Publishing.**
- **Scientific Data:** accepts only CC BY or CC0. The fee is €2,390, and the Czech CzechELib agreement does not
  cover it.
- **Data in Brief:** $1,600.
- **NeurIPS 2027 Evaluations & Datasets:** about May 2027; needs Croissant metadata with the Responsible-AI
  fields.
- **Fee-free open access:** Wood Science and Technology, European Journal of Wood and Wood Products, and Machine
  Vision and Applications are covered by CzechELib.
- **Zenodo:** 50 GB per record, raised to 200 GB by a self-service quota increase; at most 100 files.
- **Licence knock-on:** nnFoundationCNN is CC BY-SA 4.0, so b05's weights are CC BY-SA. Keep that model out of
  label generation so the labels can stay CC BY.

## 3. Research questions

| RQ | question | thesis chapter | main evidence |
|---|---|---|---|
| RQ1 | How accurate are the labels per class, measured independently of the pipeline? | Dataset | blind point audit (0.2), pins on held-out logs (1.4), hand labels for knot and rot |
| RQ2 | What does a model trained on all the data reach, which lever contributes what, and how does accuracy grow with the number of logs? | Benchmark | arms b01/b02/b05/b05c (1.1), cross-validation (1.4), scaling curve (1.5), quality ablation (1.6) |
| RQ3 | What survives at an industrial scanner's resolution? | Application | degraded-CT study (2.3) |
| RQ4 | Are the model's errors small enough for grading and sawing decisions? | Application | per-knot errors (2.1), EN 1316-1 grade agreement (2.2), virtual sawing (2.4) |
| RQ5 *(optional)* | Do sparse drawings compiled into rules give labels as good as manual ones, for a fraction of the effort? | Method | effort ledger, ablation ladder, second annotator (Phase 4) |

---

## Phase 0 — Freeze v1.0 (now → about 1 December)

**0.1 Decide the two per-log conventions (your decision).**
- **Inner bark.**
  - (A) Apply your deeper bark line to every log. The 13 other logs look like the 8 you drew deeper. The gold
    would need it too.
  - (B) Keep per-log offsets and score bark with a tolerance: NSD at about 4.5 mm, or an ignore band around the
    line.
  - *Recommendation:* (A) if you consider inner bark to be bark (you drew it on 10 logs), plus NSD for bark either
    way. (B) is honest, but it leaves a known inconsistency in the training labels.
- **The bark–wood seam.** It is Insect on DUB_16/17/18/22/40, Crack on DUB_21/30 and Background elsewhere. If the
  seam on DUB_21/30 is not physically different, pick one class. Otherwise keep the rulings.
- **Either way:**
  - release a per-log `conventions.csv` (inner-bark offset, seam class, stripe ruling);
  - release a **convention mask**: the voxels a per-log ruling decided. The benchmark can then report scores with
    and without them, so nobody has to guess.

**0.2 Blind point audit: the measurement RQ1 needs, in clicks rather than painting.**
- **Sampling:** a stratified random sample of about 600 voxels, 100 per labelled class (wood, knot, rot, bark,
  crack, insect), drawn from all 31 logs.
- **Controls:** about 100 more from the gold parts.
- **The page** shows the CT only, without labels, with a crosshair on the point. You click the class, or
  "unsure". About 5 s per point, so about 1 h.
- **Outputs:**
  - per-class precision of the labels with Wilson intervals;
  - area-weighted per-class accuracy, the stratified estimator used for land-cover maps (Olofsson et al. 2014);
  - your agreement with the CVAT annotators on the gold points: an inter-rater number nobody has measured yet.
- **Repeat** 100 points two weeks later for intra-rater agreement.
- **Why it matters:** it is the old "annotator agreement" item (0g of NEXT_EXPERIMENTS) made possible without
  voxel painting, and Scientific Data's Technical Validation section needs exactly this. It also calibrates every
  other number. If you agree with the labels at rot points only 75 % of the time, a rot Dice of 0.76 is near the
  ceiling.
- **Pre-registration:** fix the sampling seed and commit the sample before looking at any model output.

**0.3 Licence, permission and packaging.**
- **Ask ČZU (the scan provider) in one email for:**
  1. written permission to publish the CT and labels under CC BY 4.0, commercial use included;
  2. DUB_32 again (the zip is truncated) and DUB_7/33/38, which were never in the working copy;
  3. any human grading or sawing records of these logs;
  4. oak prices per grade.

  Point 2 matters most for science. Logs that no rule, pin or model has seen would be the only truly untouched
  test set.
- **Package:**
  - CT as int16 NIfTI, labels as uint8, cropped to the log;
  - README in datasheet form;
  - Croissant metadata with the RAI fields (`rai:machineAnnotationTools` = the voters and rules);
  - the conventions guide with figures;
  - per-log provenance CSV;
  - `splits.json`, the evaluation script and SHA256 checksums;
  - CITATION.cff;
  - code under MIT or Apache-2.0.
- **Hosting:** Zenodo for the DOI, mirrored on Hugging Face.

**0.4 A stop rule for label rounds.** Freeze when the last round changed less than about 1 L outside a convention
decision, and when the error triage of 1.8 flags real errors in fewer than 20 % of its top 50. Corrections after
v1.0 go into v1.1, with a changelog.

## Phase 1 — Benchmark and the model (now → about 15 December)

**1.1 Finish and read the arms.** b02 and b01 end 20–21 Nov and b05c about 20 Nov evening; scoring is chained.
- **Read-out:**
  - b05 − b05c = pretraining;
  - b05c − b02 = the 192³ patch with z-score input (context along the log);
  - b01 − b02 = the wood recipe.
- **Prediction (literature):** b05 − b05c falls between 0 and +0.02.
- **Decision:**
  - Even with no pretraining gain, the pretrained 300-epoch recipe (12 h) is about 3× cheaper than training from
    scratch for 1,000 epochs (b05c, about 39 h at 139 s per epoch). It becomes the workhorse for everything below,
    unless b05c beats it by at least 0.01 on at least 4 of 5 logs.
  - Use the claim rule from section 2 for every comparison.

**1.2 Rescore everything against gold v9** and keep the hand-label scores next to it (CPU only).

**1.3 Metrics to add to `bench-eval`.**
- per-component scores (CC-Dice, panoptica's detection F1) for knot, crack and insect;
- NSD at 1 mm for crack and at the bark tolerance for bark;
- insect split into "at the cambium" (within 5 mm of the bark/wood line) and "in the wood";
- per-knot diameter and position errors (shared with 2.1);
- a two-level bootstrap: logs, then parts within each log.

**1.4 Cross-validation over the 31 logs: the second evaluation axis.**
- **Setup:** 5 folds (about 25 logs train, 6 test), the 1.1 winner's recipe, about 60 GPU-h. Score each held-out
  log against:
  - (a) its labels;
  - (b) **your pins on it**: human points at hard places, independent of the rules;
  - (c) the point-audit points that fall on it.
- **What it gives:** n = 31 test logs instead of 5, so intervals about 2.5× tighter. The out-of-fold predictions
  also feed 1.8.

**1.5 The scaling curve: does another labelled log pay?**
- **Setup:** nested subsets of 4, 8, 16 and 31 logs; 2 seeds at 4 and 8; the same test (gold v9 + hand labels).
  About 7 runs, roughly 85 GPU-h, or about 45 with the PGPS efficiency trainer.
- **Fit:** D(n) per class.
- **Prediction:** knot, bark and wood plateau by about 16 logs; crack and insect are still rising at 31.
- **Decision:** for a class whose 16 → 31 gain is under 0.01, more logs will not help and label quality will.
  Otherwise the curve tells a future project how many logs to label.

**1.6 The label-quality ablation, almost free.**
- **Setup:** train the same recipe on the same 31 logs with the labels of 2026-10-13 (before review 2) and of
  2026-11-20. That is 2 runs, about 24 GPU-h.
- **Scoring:** knot and rot against the hand labels; everything against the point audit.
- **What it answers:** what seven review rounds bought the *model*. It is the "quality vs quantity" result
  (Jaus et al.) in this domain, and the central number for the methods paper.

**1.7 Whole-log inference with nnU-Net 2.9's streaming predictor.**
- **Install:** in a separate venv on a pinned commit. It needs Python ≥ 3.11; the cluster has 3.12.
- **Check:** at least 99.99 % voxel agreement with the current predictor on the two longest logs, with peak RAM
  under 20 GB.
- **Then:** predict all 36 logs with the final model, timed, which also gives the deployment speed for RQ3.
- **Also measure:** what dropping test-time mirroring costs. It is about 8× faster.

**1.8 Label-error triage from the out-of-fold models.**
- **Ranking:** rank the components where the out-of-fold model and the labels disagree confidently.
- **Calibration:** measure the ranking's precision on the gold logs first.
- **Decision:** if at least 40 % of the top 50 are real errors, they become the next (last) review round on your
  page; under 20 %, stop.

**Not in this phase, and why:**
- more loss arms (point 1 above);
- Mamba, xLSTM or new transformers: no fair comparison beats ResEnc-L by more than about 1 Dice. Keep PrimusV2-M
  (b03) only as an optional baseline row;
- in-domain self-supervised pretraining on 36 logs: no evidence for CNNs at this size;
- MedNeXt-v2: still no code;
- soft-label and normalisation arms, unless 1.4 shows the healthy-wood intensity varies by more than 10 % between
  logs.

## Phase 2 — From voxels to decisions (December → February)

**2.1 Defects as objects (2–3 weeks, CPU).** Turn the labels into a per-log table:
- **Knots:** axis from the pith, insertion angle, diameter profile (short axis), length, radial extent, and
  whether the knot reaches the surface or is overgrown.
- **Cracks:** type (radial check, heart, ring or star shake), length and depth.
- **Rot:** volume and position.
- **Insect galleries:** count per metre.

Feasibility was checked on two logs (see *Knot test* below). Then compare model and labels per object:
- detection rate;
- diameter error, against the published 3.4–5.1 mm;
- axial and angular error.

These are the numbers wood science reports, and the ones a sawmill needs (knot diameter matters most for value).

**2.2 Grade-relevant measurements, with EN 1316-1 as an illustration (2–3 weeks, CPU).**
- **Engine:** compute, from the labels and from the model, the quantities the standard grades on:
  - sound and unsound knots per metre by size class (2/3/4/6/10 cm, measured on the short axis);
  - shakes, rot and insect holes;
  - pith eccentricity;
  - sweep.

  Report agreement between model and labels per quantity and per size class.
- **What it cannot be:** a true grade needs a 2–3 m log, and these sections are 0.5–0.7 m. Present the grade
  as "the class this section's defect rates would give", not as a log grade. Full-length grading needs
  full-length logs, a point for future work and for the industrial partner.
- **Missing attribute:** the standard separates sound from unsound knots, and the labels do not. Add it per knot
  instance, not as a voxel class: a knot touching rot or with a dark core is a candidate unsound knot. Confirm it
  with one click per knot on a page; earlier rounds show you will click, not paint.
- **Validation:** if ČZU has human grades for these logs (0.3), this is the real test. Otherwise grade agreement
  between model and labels is the claim.

**2.3 What an industrial scanner can see (2–3 weeks, about 50 GPU-h).**
- **Data:** degrade the CT to 1×1×10 mm (CT Log) and 1.1×1.1×5 mm (TreeTrace), with matched noise.
- **Model:** first run the current model, expected to fail; then retrain with the degradation as augmentation.
- **Outputs:** per-class Dice, per-object detection and grade agreement as a function of resolution.
- **Prediction:** knots ≥ 10 mm, rot and bark survive at 1×1×10 mm; cracks and galleries do not.
- **Why it matters:** no one has published this for oak, and it is the question an industrial partner asks first.
- **Optional:** a cross-species check on TreeTrace_spruce (bark, knots).

**2.4 *(Optional, highest value, 6–8 weeks)* Open-source virtual sawing with EN 975-1 board grading.**
- **Simulation:** saw each log through-and-through and to a typical Czech pattern, rotated 0–180° in 15° steps.
  Grade each board face from the knots, rot, cracks and insect holes it cuts. Price the boards.
- **Results:**
  - the value gain of the best rotation over the mean and over a fixed rotation (literature: 15–24 % for
    hardwoods);
  - the **value regret of using the model**: the value lost when the model's prediction, not the labels, picks
    the rotation. That answers "does a Dice of 0.78 matter?" in money.
- **Risks:**
  - colour, grain and drying checks are invisible in CT;
  - there are no sawn boards to validate against;
  - oak prices are needed (0.3).
- **No open tool:** none was found that saws CT volumes, so the simulator is itself a contribution.
- **Short boards:** a 0.6 m section gives 0.6 m boards. That matches short oak products (parquet lamellas,
  furniture blanks) better than sawlogs, so frame the value study that way. Absolute value gains will not
  transfer to 4 m logs; the *value regret* comparison (model vs labels) does.

## Phase 3 — Papers and thesis

- **By about 20 December (VýLeT):**
  - v1.0 on Zenodo with a DOI;
  - an arXiv preprint (data descriptor + benchmark);
  - code, splits and baseline weights on GitHub.
- **January 2027:** Scientific Data descriptor. The point audit and the benchmark go into Technical Validation.
  It needs the €2,390 fee or a waiver; the fallback is Data in Brief.
- **Spring 2027:** the application paper (2.1–2.3, maybe 2.4) to Wood Science and Technology or the European
  Journal of Wood and Wood Products. Both are fee-free through CzechELib.
- **Thesis:** chapters follow RQ1–RQ4. The September dataset paper's screening and negative results become
  the "what does not matter" chapter.

## Phase 4 *(optional)* — The labelling method as a contribution

- **Framing:** "interactive data programming for volumetric segmentation": sparse, imprecise reviewer drawings are
  read against the CT and compiled into labelling rules. The nearest work is weak supervision for segmentation
  (Hooper et al. 2021), corrective annotation (RootPainter), AI labels with human revision (AbdomenAtlas-8K) and
  light-feedback refinement (SCORE 2025). None of them compiles drawings into rules validated on held-out drawings.
- **What reviewers will demand:**
  - an independent reference: a second annotator labelling random slabs from scratch, timed;
  - an effort ledger that counts rule development, not only clicks;
  - the ablation ladder: models only → + rules → + drawings painted literally → + drawings read → + rulings;
  - downstream equivalence (1.6);
  - prospective rule generalisation: round-k rules against round-k+1 drawings.
- **Realism:** without a second annotator this is a workshop paper at best. Decide after Phase 1.

## Decisions needed from you

1. **Inner bark:** apply everywhere (A), or keep per-log offsets with a tolerance (B)? *(0.1)*
2. **The seam:** one class on all dark-band logs, or keep Insect/Crack per log? *(0.1)*
3. **The email to ČZU:** licence and permission, DUB_32/7/33/38, grading records, prices. *(0.3)*
4. **About 130–170 GPU-h for Phase 1** (cross-validation 60, scaling 45–85, quality ablation 24, streaming 2),
   plus about 50 for Phase 2's resolution study. The current campaign (b01, b02, b05, b05c) used about 155.
5. **About 1 h of clicks for the blind point audit**, plus 15 min two weeks later.
6. **A second annotator** (the earlier CVAT annotator?) for 4–6 sub-volumes, if Phase 4 or a stronger RQ1 is
   wanted.
7. **Your thesis deadline and the article fee budget.** I assumed submission in spring 2027.
8. **Trees vs logs:** are the DUB sections from 40 different trees, or several sections per tree? If several,
   every split (cross-validation, scaling, the official one) must group by tree. Ask ČZU if you do not know.

## Week by week until Christmas

| week | work | needs you |
|---|---|---|
| 20–27 Nov | arms finish and are scored; gold v9 rescore; new metrics (1.3); streaming predictor check (1.7); point-audit page built | decisions 1–3, the email |
| 27 Nov–4 Dec | point audit; cross-validation and scaling runs submitted; quality ablation; v1.0 candidate | 1 h of clicks |
| 4–11 Dec | object tables (2.1) on all logs; degraded-CT inference (2.3); datasheet, Croissant; paper draft | reading the draft |
| 11–20 Dec | v1.0 frozen and published (after permission); arXiv; VýLeT deliverable | final check |

## Knot test (feasibility of 2.1)

**How it was run (2026-11-20).**
- **Input:** the labels of release 2026-10-19, on the laptop, downsampled 2×.
- **Script:** the session scratchpad's `feas/knots.py`. It may be wiped; it is about 50 lines and quick to
  rewrite.
- **Method:** connected components of Knot of at least 50 mm³. For each: a PCA axis; diameter as twice the 95th
  percentile of the distance from that axis; radial extent as a fraction of the log's equivalent radius in each
  slice.

**DUB_10** (0.49 m, radius 160 mm):
- 17 knots, 3 of them reaching the surface.
- Typical knot: 70–135 mm long and 9–17 mm across, crossing the log (axis within 4 % of perpendicular), from
  0.12–0.25 of the radius out to about 0.9. These are plausible branch knots, with sizes in the range EN 975-1
  grades on.
- Also: 125 crack components, 13 cm³ of rot, 2 insect components.

**The finding that matters for 2.1.** The largest "knot" (290 cm³) runs 249 mm *along* the log from the pith and
is 72 mm across. Either several knots merge where they meet at the pith, or the pith region carries Knot labels.
Before anything is measured, knot instances need a split centred on the pith (per angular sector, or a watershed
from the pith line). Plain connected components would report one 72 mm knot where there are several small ones,
which is exactly the error grading punishes.

## References

Collected by research agents on 2026-11-20. ✓ = read at the primary source; ~ = abstract, secondary source or
snippet only.

**Wood CT, datasets and industry**
- ✓ Longuetaud et al. 2023, TreeTrace_spruce, *Ann. For. Sci.* 80:9, doi:10.1186/s13595-023-01178-8; data
  doi:10.57745/WKLTJI
- ✓ Seibold et al. 2022, *Sci. Rep.* 12:16150, doi:10.1038/s41598-022-20377-3
- ✓ Hossain et al. 2026, KnotSegNet3D, *Wood Sci. Technol.* 60:54, doi:10.1007/s00226-026-01771-w
- ✓ Bajić et al. 2025, *Eng. Appl. AI* 162:112295, doi:10.1016/j.engappai.2025.112295
- ✓ Gergel' et al. 2026, *Forests* 17:425, doi:10.3390/f17040425
- ✓ Vacek et al. 2024, *Forests* 15:2207, doi:10.3390/f15122207 (Slovak CT.LOG, 91 logs, oak included)
- ~ Xie et al. 2024, *Comput. Electron. Agric.* 224:109244. Its 2026 follow-up in *J. For. Res.* is **retracted**.
- ✓ MiCROTEC CT Log product pages; Rais et al. 2017, *Ann. For. Sci.* 74:28 (1×1×10 mm), via the Beaulieu &
  Dutilleul 2019 review, *Can. J. For. Res.* 49:1173
- ✓ Berglund et al. 2013, *Comput. Electron. Agric.* 90:152; ✓ Fredriksson et al. 2014, *BioResources* 9:816
- ~ Stängle et al. 2015, *Ann. For. Sci.* 72:57; ✓ (abstract) Chang et al. 2005, *For. Prod. J.* 55(10):49;
  ✓ (abstract) Chang & Gazo 2009, *For. Prod. J.* 59(11/12):56
- ✓ Johansson 2013 (Luleå licentiate thesis); Johansson et al. 2013, *Comput. Electron. Agric.* 96:238;
  Longuetaud et al. 2012, *Comput. Electron. Agric.* 85:77; Roussel et al. 2014, *Comput. Electron. Agric.* 104:46
  (the last three via the review and the thesis)
- ✓ Nocetti et al. 2025, *Forests* 16:421 (EN 1316-1 table). ~ EN 975-1 limits from a trade guide.
- ✓ Jung et al. 2024, VoroCrack3d, *Data in Brief*, doi:10.1016/j.dib.2024.110474 (synthetic cracks on real CT)

**Methods and evaluation**
- ✓ Ulrich et al. 2026, nnFoundation, arXiv:2609.26924 (supplement 7.2: non-medical transfer)
- ✓ Jaus et al. 2025, "Good Enough?", arXiv:2505.20928 (MICCAI 2026)
- ~ Vorontsov & Kadoury 2021, arXiv:2107.02189 (bias in label noise)
- ✓ Rottmann & Reese, arXiv:2207.06104 (label errors in segmentation)
- ✓ Gottlich et al. 2023, *J. Digit. Imaging* 36:1770 (scaling-curve fit)
- ✓ Fischer et al. 2024/2025, PGPS, arXiv:2407.07853 / 2510.23241
- ✓ nnU-Net 2.9 changelog and repository (streaming predictor, `_SV` trainers)
- ~ Jaus et al., CC-Metrics, arXiv:2410.18684; ~ Kofler et al., panoptica, arXiv:2312.02608; ~ Maier-Hein et al.
  2024, Metrics Reloaded, *Nat. Methods* 21:195
- ~ Arora et al. 2025, arXiv:2508.11374 (skeleton recall re-test)
- ~ Olofsson et al. 2014, *Remote Sens. Environ.* 148:42 (stratified accuracy assessment), from memory, not
  re-checked
- ✓ Qu et al. 2023, AbdomenAtlas-8K, arXiv:2305.09666; ✓ Hooper et al. 2021 (ICLR); ✓ Smith et al. 2022,
  RootPainter; ~ de Langlais et al. 2025, SCORE, arXiv:2511.02576

**Publishing**
- ✓ Scientific Data: fee and licence policy pages; ✓ Elsevier price list (05-Oct-2026); ✓ CzechELib Springer
  Nature eligible-journal list; ✓ Zenodo quota documentation; ✓ NeurIPS 2026 Evaluations & Datasets call and
  Croissant RAI requirements
