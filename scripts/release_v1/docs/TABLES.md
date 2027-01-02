# The tables

One CSV per topic, comma separated, with a header line. Volumes are in cm³ unless the column says litres.

## overview.csv: one row per folder in `train/` and `test/`

| column | meaning |
|---|---|
| `case` | the folder name |
| `log` | the log it belongs to; the parts of a test log share it |
| `set` | `train` or `test` |
| `scan_name` | the name of the scan in the paper and in the code (DUB_n for training logs, dub_n for test logs) |
| `stem` | logs with the same value were cut from the same tree; empty when no partner is known |
| `voxels_x`, `voxels_y`, `voxels_z` | the size of the volume; z runs along the log |
| `voxel_x_mm`, `voxel_y_mm`, `voxel_z_mm` | the size of a voxel |
| `length_m` | the length of the volume along the log |
| `scored_length_m` | the same without the slices of class 7 |
| `diameter_mm`, `diameter_min_mm`, `diameter_max_mm` | median, smallest and largest diameter over the slices, from the area of wood and bark |
| `wood_and_bark_litres` | the volume of classes 1 to 6 |

## class_volumes.csv: the volume of each class

One row per folder. The columns are named after the classes, for example `insect_galleries_cm3`. The numbers describe `labels.nii.gz`.

## label_changes.csv: from `labels_benchmark` to `labels`

One row per log and pair of classes: the class before, the class after, and the volume that moved.

## conventions.csv: the settings of each training log

| column | meaning |
|---|---|
| `bark_type` | what lies under the bark: `ordinary`, `dried sapwood band`, `bright bark over dried sapwood` or `bright stripe under the bark` |
| `bark_rule` | how the inner edge of the bark was found |
| `inner_bark_offset_mm` | how much deeper the bark goes because the author counts the inner bark as bark (0: not at all) |
| `seam_class` | the class of the thin gap of air between attached bark and the wood |
| `knot_stripe_zone` | logs with a bright stripe only: depths in mm at which a knot along the stripe counts as wood or as knot |
| `rot_zone_ruling` | `yes` on the one log with the special rule for its decayed heartwood |
| `void_rulings` | the number of single cavities whose class was decided one at a time |
| `author_drawings`, `assistant_drawings` | review drawings by the author, and point drawings by the AI assistant |
| `mask_inner_bark_cm3`, `mask_seam_cm3` | the volume marked in `convention_mask.nii.gz` |
| `bark_cm3` | the volume of bark on the log |

## scan_settings.csv: the settings of the scanner

One row per training log, with the names of the DICOM attributes as columns. The test logs have no scan records.

## stems.json: logs cut from the same tree

Seven trees with their logs, how the match was found, and the order of the sections along the tree where it is known.
