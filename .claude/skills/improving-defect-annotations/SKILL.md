---
name: improving-defect-annotations
description: Use when asked to improve, refine, relabel, review or measure the crack, rot or knot (or other non-bark defect) labels of the oak-log CT scans in this repo, on the 31 unannotated logs or the annotated parts, or when planning agent or human review of them.
---

# Improving defect annotations (crack, rot, knot)

Read `docs/DEFECT_ANNOTATION_GUIDE.md` in full before planning. Read `docs/AGENT_NOTES.md` for the
environment and how the user works. The points below are the ones fresh sessions got wrong
without the guide.

## Before you plan

- **Choose the lever by the error.** For cracks, rot and knots the error is boundaries and misses
  (8–12 % of volume no model proposed). Wrong components are a small part of it: perfect
  keep/delete review lifts mean Dice only from 0.771 to 0.780. Component triage worked for insect
  damage; it is not the main lever here.
- **Keep the user's work.** `data/annotation/human/human_decisions_insect1.json` holds 1,004
  human decisions on all 31 logs. They are keyed by `<log>|<class>|<component id>`. A change to
  consensus or components must carry them over.
- **Know the assembly order.** Final labels are built from component decisions, then the bark
  layer, then label 7 (ignore, at the scan ends). Inside the layer, insect, crack and rot keep their
  labels; knots become Bark. False knot bands along the bark (the models calling bright bark
  "knot") remain just below it.
- **Watch for look-alikes.** Dried sapwood (a dark band under the bark, rings intact) on
  DUB_14/16/17/18/22/23/36/40 is not rot. Bark furrows and the gap under lifting bark are not
  cracks. Lengthwise insect galleries can look like cracks.
- **Measure the user's drawings before writing a rule from them.** In round 5 (2026-11-14) two of four planned rules
  did not reach what was drawn (`scripts/review2/round5_*probe*.py`), and a grow that passed its synthetic tests
  flooded 100-350 cm³ on real logs. Pilot on the drawn logs and run a fresh whole-branch review before the full rebuild.
- **Treat CVAT as a style, not the truth.** Judge on real crops and with the user's choices, not
  on Dice against CVAT alone.

## How work should look

1. **Real crops first.** Dump slices on the cluster to `.npz` and look at them in the views that
   expose the structure: polar strips, longitudinal planes, and planes along a knot's axis.
2. **Physics first.** Write down what the defect physically is and which structure in the CT
   follows from it, before choosing features or models.
3. **Measure per log and per class.** Held-out folds only. Expect families of logs that behave
   differently.
4. **Give the user choices, not painting.** Offer candidates and a proposed default per log or per
   object. Keep it to a few hundred clicks for all logs, with spot checks instead of every
   disagreement. Bind decisions to a revision of the candidates.
5. **Ask before** spending agent quota (give the item count and cost), any GPU retraining, and
   merging into master. Each stage, from design to spec to plan, needs the user's approval.
6. **Read the user's drawings as one idea, not as separate pins.** The user draws approximately
   and repeats a pattern over many frames ("not perfect but good approximation ... get the idea").
   Start a round with `scripts/review2/new_pins_sheet.py` on the page's own images, name the
   pattern, and fix it for the whole log, including frames nobody drew on. Where a pattern can be
   learned from the CT, use the drawn columns as training data with a held-out check, as
   `bark.refine.learn_presence` does for DUB_4's bark (0.96 held out). The pins step then only
   handles the local remainder. A new rule that runs before the pins can turn earlier pins into
   `already` and undo part of what they did (round 4: crack mouths shrank DUB_13's drawn mouths),
   so let the pins read the labels without the new rule's voxels (`pins.apply(mouths=...)`) and
   compare each log's `pins.json` with the previous round's before releasing.
