# How the labels were made

This document has two parts. The first describes the corrections that lead from the benchmark labels
(`labels_benchmark.nii.gz`, label release 2026-12-02) to the labels of this version (`labels.nii.gz`, label release
2026-12-24). The second is the full labelling document of release 2026-12-02 with every convention and its date, kept as it was
written. Its log names, pins (`#n`) and commit names refer to the code repository and the review page. The corrections did not
change a convention except the one named under 1.

## Corrections after release 2026-12-02 (five rounds, 2026-12-13 to 2026-12-24)

469 registered corrections, almost all of them exact voxel lists (`configs/edits.json` and `configs/edits/` in the code repository), changed 6.1 L or
0.53 % of the material. `changes.csv` gives the volume per log and pair of classes.

1. **Insect galleries.** Short tunnels across the grain that were labelled Crack or Healthy wood are Insect galleries. A thin dark line
   of a few millimetres along the log is a gallery; one that runs for centimetres is a crack. The class grew from 1.03 L to 1.57 L.
2. **Bark.** Gaps of up to 24 slices in a continuous layer are closed, bark on bare wood is Healthy wood, and the bright stripe
   under the bark of DUB_2/29/35/39 is Healthy wood, as the convention says.
3. **Knots and rot.** Knots that ended in a flat plane, pieces missing from knots, and decayed pockets that were split into several
   classes were corrected along the log.
4. **Shifted ends.** In four scans a short end is displaced sideways by a few voxels against the rest of the log. These slices are
   now class 7: the first 39 of DUB_6, the first 21 of DUB_9, the first 32 of DUB_10 and the last 28 of DUB_8.
5. **Continuity.** Runs of one or two slices that differ from the slices on both sides take their neighbours' class.

**How they were checked.** The corrections were proposed by scripts and by AI review sessions, and viewed in the CT by AI review
sessions, on every log. The author set the conventions and asked for the rounds. All points the author had drawn were compared before
and after, and the author's label was restored where the CT supports it. No human has audited this release point by point: the
blind audit in `README.md` was made on label release 2026-11-20.

**Known problems.** Crack and rot are the least certain classes, mostly at their boundaries. Some fine cracks and galleries are
unlabelled. The bark of DUB_4, which is partly debarked, is patchy. The dark heart of a large dead limb is Knot on DUB_28 and
Healthy wood on DUB_24. A few knots on DUB_28 and DUB_40 have box-shaped outlines.
