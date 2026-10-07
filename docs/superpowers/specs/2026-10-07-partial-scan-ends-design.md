# Partial scan ends: mark them "ignore" (design)

## Problem
The 31 unannotated logs are whole scans. At each end the log is entering or leaving the field of
view: only part of the cross-section is present, and the CT is blurred. Predictions there are
mostly wrong. The 5 annotated logs were evidently cropped to full cross-sections: every first and
last slice of their volumes covers at least 91 % of the median cross-section. So the
models never trained on such slices, and the benchmark convention is "full cross-sections only".

## Decision (agreed: option b)
Keep the full CT. In the labels, mark the partial end slices with an **ignore** value, so
training, scoring and review skip them. Nothing is cropped from the released data.

## Design
1. **Detect the valid range per log, from the CT, not from the predictions.** For each slice
   along the log axis, the log's cross-section area is the largest connected region above an
   intensity threshold (Otsu over a sample of the volume). A slice is valid when its area is at
   least `T` × the median area of the central half of the log (default `T = 0.9`, matching the
   annotated logs). The valid range runs from the first to the last valid slice, pulled in by a
   margin of `M` mm on each side (default 5 mm) to drop the blurred transition. Interior dips
   (e.g. a large crack) never shrink the range; only the ends are cut.
   Output: `data/annotation/cases/<log>/valid_range.json` (axis, start, end, slices cut at each
   end, the area profile).
2. **Labels.** Final labelmaps get value **7 = ignore (partial scan)** outside the range. The
   Slicer `.seg.nrrd` gets a matching grey "Ignore (partial scan)" segment. The consensus and
   the component decisions are untouched; the ignore mask is applied last in `apply`.
3. **Review queues.** Components whose voxels lie mostly (> 50 %) outside the valid range are
   dropped from review queues and their decision is moot.
4. **Training and evaluation.** Our custom trainer's losses are not written for an ignore label,
   so a training set built from these labels is *cropped* to the valid range when it is staged
   (`wood-seg prepare` path for pseudo/benchmark labels). Evaluation excludes value-7 voxels.
5. **Quality check for you, without opening Slicer.** One image per log: the area profile with
   the cut points, plus the CT cross-section just inside and just outside each cut. All 31 go on
   one HTML page; you scroll it once and flag any log whose cut looks wrong. A per-log override
   (`start`/`end` in `valid_range.json`) fixes outliers, and re-running `apply` takes the
   override into account.

## Out of scope
Labelling the partial ends properly (option c). Changing the model or retraining. Agent review
of cracks and knots, which the gold measurements show would not pay off.

## Testing
- Unit: synthetic volume whose cross-section ramps up and down at both ends gives the expected
  range; interior dips are ignored; overrides win; label 7 is written outside the range only.
- Unit: components mostly outside the range leave the review queue.
- Real: run on all 31 logs; check the QA page; cut sizes reported per log.

## Open question for the dataset owner
`T = 0.9` and `M = 5 mm` come from the annotated logs and are a guess for the blur width. The QA
page is how they get checked.
