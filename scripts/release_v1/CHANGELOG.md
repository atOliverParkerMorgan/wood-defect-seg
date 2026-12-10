# Changelog

## {VERSION}

First packaged version, built from label release {RELEASE}.

- 31 whole logs labelled by the semi-automatic pipeline and the author's ten review rounds (1,471 drawings); the
  21 gold parts as gold v10 (the hand annotators' insect kept as Insect) plus the original hand labels.
- Label 6 renamed from *Insect damage* to *Insect galleries* (same voxels).
- New: convention masks, `conventions.csv`, acquisition and geometry metadata, `splits.json`, `evaluate.py`
  (inner-bark tolerance for Bark, insect galleries split at the cambium and in the wood), Croissant metadata,
  `metadata/stems.json` (logs cut from one tree) and the tree-grouped folds `cv_stems`.
