# Rot labels as outline levels — design (2026-10-11)

Approved by the user on 2026-10-11 after the rot diagnosis
(report: https://claude.ai/artifact/SPRaDaEBemSukgPuAogwWR). This file records what was decided and
how it is built. The diagnosis itself (error split, crops, candidate scores) is in the report and in
`docs/DEFECT_ANNOTATION_GUIDE.md`.

## Conventions (the user's answers)

- **Q1** Rot only where the CT shows decay: density loss with the ring pattern broken, mottling or
  cavities. Discolouration with intact rings is wood, the dried sapwood band included.
- **Q2** A dark seam along a knot's flank is rot where it is tissue; open air in it is crack (gap only,
  as for cracks).
- **Q3** Air enclosed in rot (cavities, slits ending inside it) is rot. Only a crack that continues into
  sound wood is crack. This replaces the rule that turned a whole rot object touching a crack into crack.
- **Q4** A dark or hollow knot centre is rot if it is at least 3 mm across; smaller, knot.
- **Q5** On dub_37, CVAT's rot on the bright branch stub at the surface and on the dark band under the
  bark is not rot. It is removed from the gold v2 rot.
- **Q6** Rot is the decayed tissue only; the rest of a rotten knot stays knot.

## What is built

1. **Crack-in-rot rule** (`postprocessing/rules.py`). `postprocess(..., rot_convention="enclosed")`
   skips the old object rule and instead turns a crack component into rot when at most 10 % of it lies
   outside rot dilated by 2 voxels. The default stays `"object"`, so training and pseudo-labelling are
   unchanged. The 31 logs' stored voters were postprocessed with the old rule, so on them Q3 takes
   effect only after a re-prediction (GPU stage 2, not approved yet).
2. **Levels** (`annotation/rot/levels.py`). Per voxel the tightest outline containing it:
   `CORE` = consensus rot (today), `WIDE` = either model's rot, `SOFT` = mean rot probability of the
   two models ≥ 0.3 (only where probability maps exist). Nested by construction. An object is a
   26-connected component of all levels.
3. **Objects** (`objects.json` per log). Volume per level, bbox, centroid, depth below the surface,
   the classes on its shell, thickness, sample voxels (for carrying decisions to a new revision), and
   kinds: `one_model` (no CORE), `near_surface` (< 15 mm deep), `seam` (thin, along the log, on a
   knot), `small_knot_core` (inside a knot, thinner than 3 mm: proposed not rot, Q4), `big` (≥ 2 cm³),
   `differs` (WIDE − CORE > 25 % and > 200 mm³ of WIDE).
4. **Proposal.** Per log: WIDE, except CORE on a dried-sapwood log (DUB_14/16/17/18/22/23/36/40)
   whose WIDE adds more than 100 mm³ within 15 mm of the surface. Per object: the log's level, except
   `small_knot_core` → not rot.
5. **Choices.** Precedence: your object choice > your log level > the proposal. Object choices are
   keyed to the revision of `objects.json` (sha1, 12 hex); a choice made on an older revision moves to
   the new object holding most of its sample voxels. Log levels are names (core/wide/soft) and carry
   over as they are.
6. **Earlier decisions** (`human_decisions_insect1.json` and later exports). Kept by voxel overlap:
   an object with ≥ 50 % of its voxels in a rot component you deleted is not rot and is not shown; voxels
   of any other component you decided (relabels to rot included) and all insect voxels are never
   changed by the level step.
7. **Step 1b in `apply`**, after the component decisions and before the bark layer. For each object,
   voxels of the chosen level become rot where the step-1 label is wood, knot or rot; rot voxels of the
   object outside the chosen level fall back to the other model's label where one model said rot, or
   to the object's shell class (knot or wood) where both did. Then the bark layer (rot keeps its label
   inside it) and label 7, as before.
8. **Review page** (`annotate rot-report`, `rot_page.html`). Per log the level buttons and the log's
   four largest objects drawn with every level; then up to 6 spot checks spread over the kinds, plus
   every `big` object. Keys `1`/`2`/`3` level, `D` not rot, `K` log level, `U` unsure, `J`/`K`… see the
   page. The 5 annotated logs come first, CVAT hidden, for calibration (`annotate rot-score`).
9. **Gold v2 fix (Q5)**: `annotate rot-gold-fix` writes the removed dub_37 rot as
   `data/annotation/gold_rot_fix/<case>.nii.gz` and applies it to `data/raw/labels_bark_v2/`.
10. **GPU stage 1** (`annotate rot-probs`, `scripts/submit_rot_probs.sh`): each model's held-out fold
    re-predicts its parts with probabilities saved; kept as uint8 rot/knot/crack maps plus the raw
    label, in `data/annotation/rot_probs/<d2|d11>/`.

## Not built (later, if wanted)

A detector for rot no model proposed (22 % of the error on the annotated parts, mostly dub_37 and
dub_11); GPU stage 2 for the 31 logs (about 50 GPU-hours, needs the user's yes).
