# Oak log CT defect segmentation dataset, version {VERSION}

X-ray CT volumes of 36 oak (*Quercus*) log sections with voxel labels in seven classes: 31 whole logs labelled by a
documented semi-automatic pipeline under the author's review, and 21 hand-labelled parts of 5 further logs that form
the test set. Built from label release `{RELEASE}` (code commit `{CODE_COMMIT}`). {DOI_LINE}Code: {REPO_URL}.

This README follows the *Datasheets for Datasets* questions (Gebru et al., 2021). `croissant.json` carries the same
facts as machine-readable metadata, including the Responsible-AI fields.

## Contents

| path | what |
|---|---|
| `logs/<log>/ct.nii.gz` | CT of a whole log section, int16 (scanner units, HU-like), NIfTI |
| `logs/<log>/labels.nii.gz` | labels 0-7 (table below) on the CT's grid: **the labels to use** |
| `logs/<log>/labels_benchmark.nii.gz` | the earlier labels (release `{BENCH_RELEASE}`) that the published baselines were trained on; use them only to reproduce those scores |
| `logs/<log>/convention_mask.nii.gz` | voxels decided by a per-log convention: `value & 1` inner-bark band, `value & 2` bark/wood seam |
| `gold/<part>/ct.nii.gz`, `labels.nii.gz` | the 21 hand-labelled parts (gold v10: the hand labels passed through the same conventions) |
| `gold/<part>/labels_hand.nii.gz` | the original CVAT hand labels, untouched by any rule |
| `splits.json` | the official split, leave-one-gold-log-out folds, 5-fold cross-validation grouped by tree (`cv_stems`) |
| `evaluate.py` | the official scoring (numpy, scipy, nibabel) |
| `conventions.csv` | the conventions and the number of review drawings per log |
| `metadata/acquisition.csv`, `metadata/geometry.csv` | scanner settings per scan; length, diameter and spacing per log |
| `metadata/log_ids.csv` | each log's public number, scan id (DUB_n, dub_n) and stem |
| `metadata/stems.json` | which logs were cut from one tree (7 stems hold 18 of the 31 logs, matched by their end faces) |
| `volumes.csv` | class volumes per log and part, cm³ (of `labels.nii.gz`) |
| `changes.csv` | volume that differs between `labels_benchmark` and `labels`, per log and pair of classes, cm³ |
| `LABELLING.md` | the full labelling conventions and how each step made the labels |
| `provenance/` | per-log records of every pipeline step and review drawing |

{N_LOGS} logs and {N_PARTS} gold parts. Log sections are {LENGTHS} long and about {MEDIAN_DIAMETER} across (median
diameter).

## Download and loading

On Zenodo the package comes as tars (`logs_ct.tar`, `logs_labels.tar`, `gold.tar`, `provenance.tar`,
`metadata.tar`) and the top-level files. Extract every tar into one folder to get the layout above, then check it
with `sha256sum -c SHA256SUMS`.

```python
import nibabel as nib, numpy as np
ct = nib.load("logs/DUB_10/ct.nii.gz")
img = np.asarray(ct.dataobj)                                   # int16, scanner units
lab = np.asarray(nib.load("logs/DUB_10/labels.nii.gz").dataobj, np.uint8)
spacing_mm = ct.header.get_zooms()[:3]                          # per array axis
```

Labels share the CT's grid and affine. Which array axis runs along the log is `log_axis` in
`metadata/geometry.csv`. Voxels labelled 7 (partial scan at the log's ends) are not scored; leave them out of
training as well (nnU-Net: declare 7 as the `ignore` label).

## Labels

| id | class | what it is |
|---:|---|---|
| 0 | Background | air, the scanner support, air in voids that are not a defect |
| 1 | Healthy wood | log material that is none of the classes below |
| 2 | Knot | embedded branch bases (sound and dead knots are one class) |
| 3 | Rot | decayed tissue: density loss with the rings broken, mottling, cavities |
| 4 | Bark | the layer from the outer surface to the bark/wood boundary |
| 5 | Crack | open gaps (radial checks, heart, ring and star shakes, surface checks): the gap plus about one voxel |
| 6 | Insect galleries | galleries and holes of wood-boring insects, with the dark wood along them |
| 7 | Ignore | logs only: slices where the log enters or leaves the field of view; never scored |

Label 6 was called *Insect damage* in earlier releases. The voxels are the same; the new name says what is labelled.
Where classes compete: insect > crack > rot > bark > knot > background > healthy wood.

Class volumes:

{VOLUMES_TABLE}

## Motivation

Logs are sawn by fixed patterns, and the defects inside them (knots, cracks, rot, insect galleries) are found only
after sawing. CT shows them beforehand. No public CT dataset of logs had voxel labels for internal defects, and none
for a hardwood. The nearest public set, TreeTrace_spruce (Longuetaud et al. 2023), has 100 spruce logs with labels made
automatically by the scanner's software at 1.1 × 5 mm, without rot, cracks or insect damage. This dataset adds oak,
sub-millimetre voxels, internal defects, and labels reviewed by the author on every log and measured by a blind audit. It continues the
author's bachelor thesis (*Detection and Classification of Defects in Oak Logs from CT Scans*, 2026) and was made in the VýLeT 2026
student research programme at the Faculty of Information Technology, Czech Technical University in Prague.

## Collection

- Scans of oak log sections provided by the Czech University of Life Sciences Prague (ČZU).
- The 31 log scans in `logs/` were taken on a Siemens SOMATOM Scope (medical CT) on 28-29 June 2022: 130 kV, B60s
  kernel, 0.75 mm slices, 22-71 mA (`metadata/acquisition.csv`). Acquisition records of the 5 gold logs are not part
  of this release.
- Voxels: 0.58-0.83 mm in-plane, 0.40 mm along the log on most logs (0.43-0.74 mm on DUB_2/4/6/8/9/10).
- 40 logs were scanned. Scan 32's archive is truncated, and scans 7, 33 and 38 were not in the working copy; they are absent.
- Logs are numbered log_01-log_31 (whole logs, in scan order) and log_32-log_36 (the logs with gold parts).
  `metadata/log_ids.csv` gives each log's scan id (DUB_n, dub_n), the name the labelling records and earlier
  releases use, and its stem.
- Several sections come from one tree: 7 stems hold 18 of the 31 logs (`metadata/stems.json`, matched by their end
  faces and checked by eye). Cross-validate with `cv_stems`, which never splits a stem. The gold log dub_1 shares a
  stem with the training logs DUB_10 and DUB_19, so the official split has one such overlap.

## Labelling

**Gold (test set).** Five logs (dub_1, dub_3, dub_5, dub_11, dub_37; 21 parts) were labelled voxel by voxel in CVAT
by two annotators, one of whom also reviewed every annotation. `labels_hand.nii.gz` keeps their labels as drawn. `labels.nii.gz`
is gold v10: the same labels passed through the conventions the logs follow (bark as a layer, crack width, air inside
the log assigned to its defect, bark only where bark is), except that the annotators' insect galleries keep their
class where the "touching insect and crack are one object" rule would make them Crack (gold v9 had turned 70 % of
dub_37's hand-labelled galleries into Crack). Bark, healthy wood and crack width in the gold therefore partly follow
the pipeline's rules; knot, rot and insect galleries are the annotators' own.

**Logs.** No voxel was painted by hand:

1. two nnU-Net models trained on the gold logs vote;
2. rules computed from the CT fix each class: bark as a layer solved in a polar frame, cracks redrawn from the CT at
   one voxel of margin, air inside the log assigned to the defect around it, rot against crack by the tissue around
   the air, insect galleries as enclosed holes;
3. the author reviewed every log on a web page (cross-sections and 16 radial planes) over {N_ROUNDS} rounds. {N_DRAWINGS} sparse
   drawings (clicks, lines and filled areas, about 9 h of drawing) were read against the CT rather than painted:
   an area changes only the voxels of its class that the CT supports. Repeated patterns became rules or per-log
   rulings, checked on drawings held out of the fit. This state is `labels_benchmark.nii.gz`;
4. five further rounds of corrections, made and checked in the CT with AI review sessions on every log at the author's request,
   changed 0.53 % of the material: mostly the bark line, and insect galleries that had been labelled crack or wood. In four
   scans, a short end that is shifted against the rest of the log became class 7. This state is `labels.nii.gz`.

`LABELLING.md` gives every convention with its date; `provenance/<log>/` records each step. Of {N_RECORDS} drawing
records, {RECORDS_HELD} hold in `labels_benchmark.nii.gz`.

**Conventions that differ per log.** On 8 logs the author drew the inner bark as bark, so the bark/wood line lies
1.75-4.5 mm deeper there. The thin air seam between attached bark and the wood is labelled where the author drew it:
Insect galleries on DUB_16/17/18/22/40, Crack on DUB_21/30, air elsewhere. No model can learn a per-log choice from
the CT, so these voxels are marked in `convention_mask.nii.gz`. `evaluate.py --ignore-dir` scores without them, and
Bark is also scored with a 4.5 mm boundary tolerance.

## Quality of the labels

The audit was made on label release 2026-11-20. Until `labels_benchmark` 0.03 % of the material changed, and until `labels` a
further 0.53 %. The later corrections were checked in images by AI review sessions, not by a new human audit.

{AUDIT}

The pipeline without any human input scores mean Dice 0.79-0.83 against the gold. That figure partly measures rules
agreeing with themselves; the audit above does not, because the author named each voxel from the CT alone.

## Benchmark

`splits.json`:

- **official**: train on the 31 logs, test on the 21 gold parts;
- **lolo_gold**: five folds, each holding out one gold log;
- **cv_stems**: five folds over the 31 logs that never split a tree (`metadata/stems.json`), scored against their own
  labels (agreement with the pipeline labels, not hand ground truth; the published value used `labels_benchmark`);
- **cv_logs**: the earlier random five folds, kept to compare with earlier results; it puts logs of one tree on both
  sides, so its scores are optimistic.

Name each prediction `<case>.nii.gz` (`dub_1_part0.nii.gz`, `DUB_10.nii.gz`) in one folder, on the CT's grid, then:

```
python evaluate.py --pred PRED --ref gold --split splits.json --set test             # official
python evaluate.py --pred PRED --ref logs --split splits.json --set cv_stems --fold 0 --ignore-dir logs
    # add --ref-name labels_benchmark to score against the earlier labels
```

Every case of the set must have a prediction. Results are per log
(a log's parts pooled), averaged over logs, with a bootstrap interval over the 5 test logs. With 5 test logs, a
difference of about 1 Dice point is inside the interval: compare models log by log.

The 31 logs' labels were made with models trained on the gold logs, so the official split carries the gold
annotators' style into training. It does not carry the gold voxels.

The published baselines below were trained on `labels_benchmark`. The test labels in `gold/` are the same in both releases. A second
training on labels of 2026-12-18, which held the first of these corrections, reached the same mean Dice (0.780). The models have
not been retrained on `labels.nii.gz` itself.

{BASELINES}

## Uses

**Intended:**

- training and benchmarking 3-D segmentation of internal wood defects;
- measuring which defects survive at coarser, industrial CT resolution (degrade the CT);
- defect statistics of oak (knot sizes and positions, crack types, rot);
- research on labelling with sparse review.

**Not supported:**

- grading whole sawlogs, since the sections are 0.5-0.7 m long;
- conclusions about other species, scanners or fresh (wet) logs without new data;
- separating sound from dead knots, since knots are one class.

## Distribution and licence

See `LICENSE.md`. Cite with `CITATION.cff`. Code: {REPO_URL} (commit above).

## Maintenance

Versions follow semantic versioning: corrections are v1.x and listed in `CHANGELOG.md`. Report problems as issues on
{REPO_URL}.
