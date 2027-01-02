# How the labels were made

Log names follow this package. The full record of every rule, with the date of each decision and the internal names used at the time, is in
`labelling_records/history_{BENCH_DATE}.md`.

## Test logs (`test/`)

1. Two annotators labelled 21 parts of 5 logs slice by slice in CVAT, a web tool for image annotation. They started from masks of the
   background and the bark computed from the intensities. For the defects, the model SAM 3 proposed outlines and carried them from slice to
   slice, and the annotators accepted, rejected or refined each one. Rot and insect galleries were mostly drawn by hand. Everything left inside
   the log is healthy wood. One of the annotators reviewed every annotation. These labels are `labels_hand.nii.gz`.
2. The rules below were applied to a copy: bark as a layer, the width of cracks, and air inside the log given to its defect. The author approved
   the bark boundary on all 21 parts. No review drawing was used here. The result is `labels.nii.gz`, called the *test labels*.

The rules changed three classes most: bark went from 14.3 L to 12.2 L, cracks from 2.0 L to 1.5 L and insect galleries from 21 cm³ to 50 cm³. The
galleries the annotators drew are kept, and the added ones lie mostly inside the bark. Rot lost 6 % of its volume. Knots stay almost exactly as
drawn.

## Training logs (`train/`)

1. Two nnU-Net models trained on the test logs voted on every voxel. A defect needed a majority.
2. The author went through the pieces the models had found and kept, renamed or deleted them.
3. Rules computed from the CT rebuilt each class (see "The rules" below). The author approved the bark boundary on every log and chose between a
   narrow and a wide outline for each region of rot.
4. The author reviewed every log over {N_ROUNDS} rounds on a web page that shows the CT and the labels on cross-sections and on 16 planes through the axis of
   the log. Where a label was wrong, the author clicked on it, drew a line along it or filled an area, and named the right class. A drawing was read
   against the CT and not painted in, so an area changes only the voxels that the CT supports. Corrections that kept coming back became new rules.
   The result is `labels_benchmark.nii.gz`, in which {RECORDS_HELD} of the {N_RECORDS} records of the drawings hold.
5. The author also looked at logs in 3D Slicer and reported errors by log and place, mainly on log_29 (rot labelled as crack, dark wood at the
   surface labelled as bark, missing galleries under the bark) and log_28 (incomplete rot of a large knot). They were corrected in step 6.
6. Five rounds of corrections between 13 and 24 December 2026 led to `labels.nii.gz` (see "The last corrections").

The review pages recorded every decision of the author on the training logs:

| what the author decided | when (2026) | number |
|---|---|---|
| pieces of a defect found by the models | until 7 October | 1,004 on 31 logs: 918 kept, 53 given another class, 33 deleted. 880 of them were insect galleries |
| bark boundary | 9-11 October | approved on 31 logs; another boundary chosen in 25 sectors of the circumference |
| regions of rot | 12 October | 290: narrow outline for 224, wide outline for 38, no rot for 28 |
| false knots along the bark | 12-26 October | removal accepted on 21 logs at once and on 6 more in later rounds |
| drawings on the review page | 26 October to 2 December | {N_AUTHOR_DRAWINGS} on 30 logs: 543 clicks, 315 lines, 606 filled areas |

By class, the drawings asked for insect galleries (438), healthy wood (412), bark (397), crack (98), rot (77), knot (34) and background (8). The AI
assistant added 7 clicks of its own.

Working time: hours were not logged, but every drawing and every answer of the blind audit carries a time stamp. Without pauses of more than 10
minutes, the drawings took about 9 hours (8.4 without pauses of more than 5 minutes, 9.8 without pauses of more than 30 minutes) and the audit 0.6
hours. Both are lower limits, because looking before the first entry of a session leaves no stamp. The time for the annotation of the test logs,
the other decisions in the table, the inspection in 3D Slicer and the development of the rules was not recorded.

## The rules

Where classes compete, the order is insect galleries, crack, rot, bark, knot, background, healthy wood.

| class | rule |
|---|---|
| Bark | A continuous layer from the outer surface to the first clear grey step under the bark, below the furrows. Insect galleries, cracks and rot inside the layer keep their class. Air under bark that has lifted off is background. |
| Rot | Only where the CT shows decay: lower density with broken rings, mottling or cavities. Stained or dried wood with intact rings is healthy wood. Air enclosed in rot is rot. A dark or hollow knot centre is rot when it is at least 3 mm across or mottled. A crack along the edge of rot is rot. |
| Knot | Ends where its bright core ends. The bark rim of a dead knot belongs to the knot. A knot inside the bark layer is bark, unless it is a branch stub that continues into the wood. |
| Crack | The air gap plus about one voxel on each side. Where a crack opens at the surface, its mouth is crack as well. The pith and the furrows of the bark are not cracks. |
| Insect galleries | Small round holes (1.5-6 mm across) with sound walls, tunnels, and thin branched networks that stay in one cross-section. A gallery includes the dark wood along it, up to 2.5 mm. A gallery and a crack that touch are one object: a crack if it runs at least 15 mm along the log, otherwise a gallery, unless the author decided otherwise. |
| Air inside the log | Belongs to the defect it lies in. The dim voxels of dried wood next to the bark are wood, not air. |

## Rules that differ between logs

- Inner bark: on log_14, log_18, log_19, log_22, log_23, log_25, log_26 and log_27 the author drew the inner bark as bark, so the
  boundary lies 1.75-4.5 mm deeper there, with one value per log.
- Seam: the thin gap of air between attached bark and the wood (at most 3 mm) counts as insect gallery on log_11, log_12, log_13, log_17 and log_31, as crack
  on log_16 and log_25, and as background elsewhere.
- Bright stripe: on log_01, log_24, log_28 and log_30 a bright stripe under the bark is healthy wood from halfway up its outer edge.
- log_02 is partly debarked. Where its bark remains was learned from the author's drawings.
- On log_29, networks of short fissures in the decayed heartwood are rot, and so is the clear air at the edge of the rot.

`convention_mask.nii.gz` marks the voxels decided by the first two. A model cannot learn them from the CT, because nothing in the image separates
the logs. `tables/conventions.csv` lists the settings of every log.

## The last corrections

469 corrections, almost all of them exact lists of voxels, changed 6.1 L or 0.53 % of the wood and bark.
`tables/label_changes.csv` gives the volume per log and pair of classes.

1. Insect galleries: short tunnels across the grain that were labelled crack or healthy wood became insect galleries. The class grew from 1.03 L
   to 1.57 L.
2. Bark: gaps of up to 24 slices in a continuous layer were closed, bark on bare wood became healthy wood, and the bright stripe on
   log_01, log_24, log_28 and log_30 now follows its rule everywhere.
3. Knots and rot: knots that ended in a flat plane, missing pieces of knots, and decayed pockets split into several classes were corrected along
   the log.
4. Shifted ends: in four scans a short end is displaced sideways by a few voxels. These slices now carry the value 7: the first 39 of log_03, the first
   21 of log_05, the first 32 of log_06 and the last 28 of log_04.
5. Single slices: runs of one or two slices that differed from both neighbours took their neighbours' class.

Scripts and sessions of an AI assistant proposed these corrections, and the assistant checked them in the CT on every log. The author set the
rules and asked for the rounds. Every point the author had drawn was compared before and after, and the author's label was restored
where the CT supports it. No person has audited the result point by point.

## Known problems

- Crack and rot are the least certain classes, mostly at their boundaries.
- Some fine cracks and galleries are unlabelled.
- The bark of log_02 is patchy.
- The dark heart of a large dead branch is knot on log_23 and healthy wood on log_19.
- A few knots on log_23 and log_31 have box-shaped outlines.
