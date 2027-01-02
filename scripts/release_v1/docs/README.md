# Oak log CT defect segmentation dataset, version {VERSION}

CT scans of 36 oak (*Quercus*) log sections in which every voxel has a class: healthy wood, knot, rot, bark, crack, insect
gallery or background. 31 whole sections are for training. 21 hand-labelled parts of the 5 other sections are the test set.
{DOI_LINE}Licence: CC BY 4.0. Code: {REPO_URL}.

A picture of three logs with their labels is in `docs/overview.jpg` (`0_overview.jpg` on Zenodo).

## Which files do I need?

| I want to | Download from Zenodo | Size |
|---|---|---:|
| look at one log before anything else | `1_sample_one_log.zip` | {SIZE_1} |
| read the documents, use the tables or the scripts | `2_docs_tables_tools.zip` | {SIZE_2} |
| test a model | `2_docs_tables_tools.zip` and `3_test_set.zip` | {SIZE_3} |
| train a model | also `4_training_labels.zip` and every `5_training_ct_logs_*.zip` | {SIZE_45} |
| see how the labels of a log came about | `6_labelling_records.zip` | {SIZE_6} |

Unpack every zip in the same place. They all unpack into one folder, `oak-ct-defects/`, and fit together:

```
oak-ct-defects/
  README.md               this page
  train/log_01 ... log_31     31 whole log sections, one folder each
  test/log_32_part0 ...       21 hand-labelled parts of logs 32 to 36, one folder each
  docs/                   DATASHEET.md, LABELLING.md, BENCHMARK.md, overview.jpg
  tables/                 one CSV per topic; tables/README.md explains every column
  benchmark/              the official split, the scoring script, and class names and folder lists for programs
  viewer/                 a script that draws a log, and label colours for 3D Slicer and ITK-SNAP
  labelling_records/      what each labelling step did to each log
  LICENSE.md  CITATION.cff  CHANGELOG.md  SHA256SUMS.txt
```

`1_sample_one_log.zip` holds copies of `train/{SAMPLE_TRAIN}` and `test/{SAMPLE_TEST}` with the viewer, so you can skip it if you
download everything. To check a complete download, run `sha256sum -c SHA256SUMS.txt` inside `oak-ct-defects/` (add `--ignore-missing` if you took only some of the zips).

## The files of one log

| file | in | what it is |
|---|---|---|
| `ct.nii.gz` | train, test | the CT scan: 16-bit integers in the scanner's units, which follow the Hounsfield scale |
| `labels.nii.gz` | train, test | the labels. Use this file unless you have a reason not to |
| `labels_benchmark.nii.gz` | train | the labels of {BENCH_DATE}, before the last corrections. The published models were trained on them, so you need them only to reproduce those scores |
| `labels_hand.nii.gz` | test | the labels as the annotators drew them. `labels.nii.gz` is the same annotation after the labelling rules of the training logs were applied |
| `convention_mask.nii.gz` | train | voxels whose class was decided by a rule for that log only: value 1 inner bark, value 2 the seam between bark and wood, value 3 both |

All files of a log share one voxel grid. The third array axis runs along the log.

## The classes

| value | class | what it covers |
|---:|---|---|
| 0 | Background | air, the scanner support, and air in voids that are not a defect |
| 1 | Healthy wood | wood that belongs to none of the classes below |
| 2 | Knot | the embedded base of a branch; sound and dead knots are one class |
| 3 | Rot | decayed tissue: lower density with broken rings, mottling or cavities |
| 4 | Bark | the layer from the outer surface to the wood |
| 5 | Crack | open gaps, with about one voxel around the air |
| 6 | Insect galleries | tunnels and holes of wood-boring insects, with the dark wood along them |
| 7 | Ignore | training logs only: slices at the ends of the scan where the log is incomplete. Leave them out of training and scoring |

{VOLUMES_TABLE}

## Open a log

Python:

```python
import nibabel as nib
import numpy as np

scan = nib.load("train/{SAMPLE_TRAIN}/ct.nii.gz")
ct = np.asarray(scan.dataobj)
labels = np.asarray(nib.load("train/{SAMPLE_TRAIN}/labels.nii.gz").dataobj, np.uint8)
voxel_size_mm = scan.header.get_zooms()[:3]
```

A picture without writing code (needs numpy, nibabel and matplotlib):

```
python viewer/view_log.py train/{SAMPLE_TRAIN}
```

ITK-SNAP: open `ct.nii.gz` as the main image and `labels.nii.gz` as the segmentation, then load `viewer/itksnap_labels.txt` with
*Segmentation > Import Label Descriptions*.

3D Slicer: add `viewer/3dslicer_colors.ctbl` first. Then add `ct.nii.gz` as a volume and `labels.nii.gz` with *LabelMap* ticked, and
choose the table `3dslicer_colors` for it in the *Volumes* module.

## Score a model

Save one `<folder name>.nii.gz` per test part (for example `log_33_part0.nii.gz`) in a folder `PRED`, on the grid of the CT. Then run:

```
python benchmark/evaluate.py --pred PRED --ref test --split benchmark/splits.json --set test
python benchmark/evaluate.py --pred PRED --ref test --split benchmark/splits.json --set test --ref-name labels_hand
```

The paper reports both scores. `docs/BENCHMARK.md` explains the splits and lists the published results.

## Know this before you use the data

- Some logs were cut from the same tree. If you make your own split, keep them on one side (column `stem` in `tables/overview.csv`).
- The labels of the training logs were not painted by hand. Two models, rules computed from the CT and the author's review
  drawings made them (`docs/LABELLING.md`).
- In a blind check of an earlier release, the author agreed with the label at 98 % of the sampled voxels of healthy wood, 92 % of bark,
  88 % of knot, 86 % of insect galleries, 73 % of rot and 69 % of crack. The last corrections came after that check and were reviewed by an
  AI assistant, not by a person (`docs/DATASHEET.md`).
- The test set has 5 logs, so differences of about 0.01 mean Dice between two models can be chance.
- On some logs the inner bark counts as bark and on others as wood. `convention_mask.nii.gz` marks these voxels.

## Cite

Please cite the dataset with `CITATION.cff`{CITE_DOI}. Report problems at {REPO_URL}/issues.
