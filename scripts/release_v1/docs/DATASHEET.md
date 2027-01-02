# Datasheet

Background on the dataset, in the order of *Datasheets for Datasets* (Gebru et al., 2021). The files are described in `README.md`,
the labels in `LABELLING.md` and the published scores in `BENCHMARK.md`.

This version was built from label release `{RELEASE}` (code commit `{CODE_COMMIT}` of {REPO_URL}).

## Why the dataset was made

Logs are sawn by fixed patterns, and the defects inside them (knots, cracks, rot, insect galleries) are found only
after sawing. CT shows them beforehand. No public CT dataset of logs had voxel labels for rot, cracks or insect galleries, and none
covered a hardwood. The nearest public set, TreeTrace_spruce (Longuetaud et al. 2023), has 100 spruce logs with labels made
automatically by the scanner's software at 1.1 × 5 mm, without these three defects.

The dataset continues the author's bachelor thesis (*Detection and Classification of Defects in Oak Logs from CT Scans*, 2026).
It was made in the VýLeT 2026 student research programme at the Faculty of Information Technology, Czech Technical University in
Prague.

## What it contains

- {N_LOGS} whole log sections in `train/`. They are {LENGTHS} long and about {MEDIAN_DIAMETER} across (median).
- {N_PARTS} hand-labelled parts of 5 other sections in `test/`. Four of these sections come as five consecutive parts each, one as a single part.
- Voxels measure 0.58-0.83 mm across the log and 0.40 mm along it on most logs. Along log_01, log_02, log_03, log_04, log_05 and log_06
  they measure 0.43-0.74 mm.
- Some sections come from one tree: 7 trees hold 18 of the 31 training logs. The sections were matched by their end faces, and every match was
  checked by eye (`tables/stems.json`). Test log log_32 comes from the same tree as training logs log_06 and log_14.

## How it was collected

- The Czech University of Life Sciences Prague (ČZU) scanned the log sections and provided the scans.
- The 31 training logs were scanned on a Siemens SOMATOM Scope medical CT on 28-29 June 2022, at 130 kV with the B60s
  kernel, 0.75 mm slices and 22-71 mA (`tables/scan_settings.csv`). The scan records of the 5 test logs are not available.
- 40 sections were scanned. Four are missing here: the archive of scan 32 is truncated, and scans 7, 33 and 38 were not in the working
  copy.
- The logs are numbered log_01 to log_31 (training, in scan order) and log_32 to log_36 (test). The paper uses the scan names
  DUB_n and dub_n; `tables/overview.csv` lists both.

## Who labelled it

- Test logs: two annotators labelled them slice by slice in CVAT, with outlines proposed by the model SAM 3, and one of them reviewed every
  annotation.
- Training logs: a pipeline of two models and rules computed from the CT, corrected by the author with {N_AUTHOR_DRAWINGS} review drawings and by reports of
  errors seen in 3D Slicer.
  `LABELLING.md` describes the steps and the final corrections.

## How good the labels are

The audit below was made on label release 2026-11-20. From that release to `labels_benchmark`, 0.03 % of the material changed, and from
there to `labels` a further 0.53 %. The later corrections were checked in images by AI review sessions, not by a new human audit.
Its control points on the test parts refer to the test labels of that date.

{AUDIT}

Run without any human input, the pipeline scores a mean Dice of 0.79-0.83 against the test labels. That figure partly measures rules
agreeing with themselves. The audit does not, because the author named each voxel from the CT alone.

## What it can be used for

The dataset was made to

- train and compare 3D segmentation models for defects inside wood;
- find out which defects remain visible at the coarser resolution of industrial scanners, by degrading the CT;
- measure defects in oak, such as the size and position of knots, the types of cracks and the extent of rot;
- study labelling with sparse human input.

It does not support

- grading whole sawlogs, since the sections are 0.5-0.7 m long;
- conclusions about other species, other scanners or fresh (wet) logs without new data;
- telling sound knots from dead ones, since knots are one class.

## Licence, versions and contact

The data are released under CC BY 4.0 (`LICENSE.md`). Corrections appear as versions 1.x and are listed in `CHANGELOG.md`. Report problems at
{REPO_URL}/issues.
