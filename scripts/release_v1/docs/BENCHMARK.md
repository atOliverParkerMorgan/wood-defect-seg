# Benchmark

The official split, the scoring script and the published results. All commands run inside `oak-ct-defects/`.

## Splits

`benchmark/splits.json` holds these sets:

| name | what it is |
|---|---|
| `train`, `test` | the official split: train on the 31 logs, test on the 21 parts of the 5 test logs |
| `lolo_test` | five folds that each hold out one test log; the other four join the training logs |
| `cv_stems` | five folds over the 31 training logs that never split a tree. A log is scored against its own labels, so the score measures agreement with the labelling pipeline and not with hand labels |
| `cv_logs` | the earlier random folds, kept only to compare with older results. They put logs of one tree on both sides, so their scores are too high |

One tree lies on both sides of the official split: test log log_32 shares it with training logs log_06 and log_14. Training without
these two logs changed the mean Dice by 0.001.

## Scoring

Name each prediction after its folder (`log_33_part0.nii.gz`, `log_06.nii.gz`) and keep the grid of the CT.

```
python benchmark/evaluate.py --pred PRED --ref test --split benchmark/splits.json --set test
python benchmark/evaluate.py --pred PRED --ref train --split benchmark/splits.json --set cv_stems --fold 0 --ignore-dir train
```

`--ref-name labels_hand` (test) or `--ref-name labels_benchmark` (train) scores against the other label file. `--ignore-dir train` leaves out the
voxels marked in `convention_mask.nii.gz`. Every case of the set must have a prediction.

The script pools the parts of a log, computes the Dice per class and log, and averages over the logs that contain the class. The interval is a
bootstrap over the 5 test logs. Differences of about 0.01 lie inside it, so compare models log by log. Bark is also scored with a boundary
tolerance of 4.5 mm, the largest difference between the two rules for the inner bark.

The training labels were made with models trained on the test logs. The official split therefore carries the annotators' style into training, but no
voxel of the test set.

## Published results

The models below learned from `labels_benchmark.nii.gz` or from earlier releases, as stated. No model has been trained on
`labels.nii.gz` itself. A second run on the labels of 2026-12-18, which already held the first of the last corrections, reached the same mean
Dice (0.780). *Test labels* means `test/*/labels.nii.gz`, and *hand labels* means `test/*/labels_hand.nii.gz`. In the tables, *insect cambium* covers
galleries within 5 mm of the bark or the log's outside, and *insect wood* covers the deeper ones.

{BASELINES}
