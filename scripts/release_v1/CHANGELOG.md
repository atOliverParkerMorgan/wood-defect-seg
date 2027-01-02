# Changelog

## {VERSION}

First published version, built from label release `{RELEASE}`.

- `train/`: 31 whole logs. `labels.nii.gz` comes from the labelling pipeline, the author's {N_ROUNDS} review rounds ({N_AUTHOR_DRAWINGS} drawings), inspection in 3D Slicer and
  five rounds of corrections checked in AI review sessions. `labels_benchmark.nii.gz` keeps label release `{BENCH_RELEASE}`, on which the
  published baseline was trained.
- `test/`: 21 hand-labelled parts of 5 logs. `labels_hand.nii.gz` is the annotation as drawn, and `labels.nii.gz` the same annotation after the
  labelling rules.
- Label 6 is called *Insect galleries*. Earlier label releases and the code call it *Insect damage*; the voxels are the same.
