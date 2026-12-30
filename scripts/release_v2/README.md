# Round-12 release and v2 model runs (cluster, 2026-12-18/19)

Scripts as they ran on the cluster from `~/v2/run` (logs in `~/v2/logs`). They use nnU-Net master in
`~/venvs/nnunet-master` (pretrained trainers, Primus) and the poetry env for scoring (`wood-seg bench-eval`, code
`~/v1/code_1244bd6`). All runs are fold 5: train on the 31 logs, test on the 21 gold parts (gold v10) and the hand labels.

## Release

| Script | What |
|---|---|
| `make_release.py OUT` (`REL`, `CODE_TGZ` env) | release folder from `~/rv15/after` (round-11 builds + every final-stage edit of `configs/edits.json`): logs, gold v10, `volumes.csv`, `release.json`, README, `SHA256SUMS` |
| `release_p4.sh` | the job: `REL=2026-12-18b CODE_TGZ=rv15/code_p4.tgz sbatch release_p4.sh` |
| `nrrd18b.sh` | `seg.nrrd` of every log for the local Slicer copy (the laptop runs out of memory doing it) |

## Dataset

| Script | What |
|---|---|
| `build_shared.py`, `build18.sh` | `Dataset018_WoodR12` from `Dataset016_WoodFinal`: gold parts and unchanged images symlinked, only the 31 logs' labels re-preprocessed (a log whose crop range changed is preprocessed in full); plans, splits copied; then `nnUNetv2_extract_sampling_locations` |
| `verify18.py`, `verify18.sh` | one log of 018 against 016: shapes, properties, changed label voxels |
| `plan_primus.sh` | Primus-M ptPlans (`preprocess_like_nnssl`, shares the nnFoundationCNN data folder) |

## Training and scoring

| Script | What |
|---|---|
| `train.sh` | `nnUNetv2_train_pretrained`; `RUNS="18:5" TR=... PLN=nnFoundationCNN|PrimusM_OpenMind_MAE`; `RES` = other results root (the replica); `CONT=--c` resumes |
| `train_scratch.sh` | `nnUNetv2_train` (Primus-V3-S from scratch, 1,000 epochs, ~69 h) on the nnFoundationCNN plan; `RES` = other results root (the second run), `CONT=--c` resumes |
| `reldiff12.py`, `reldiff12.sh` | voxels changed from v1.0 (2026-12-02) to 2026-12-18 and 2026-12-18b |
| `smoke.sh` | short smoke runs of the trainers |
| `ens2.py`, `ens2.sh` | ensemble of finished models **in memory**: per case each model's probabilities at the original shape, averaged, argmax; then bench-eval. A one-model run reproduces that model's own validation exactly. It works around nnU-Net master's predictor calling the pretrained trainers' `build_network_architecture` without `input_patch_size`. |
| `score_dir.sh` | bench-eval of any folder of 21 predictions (`PRED`, `NAME`) |
| `report.sh`, `summ.py` | `wood-seg bench-compare` of every v2 result against the Dataset016 baseline -> `~/v2/report_<date>.md` |
| `gold_pin.sh` | gold v10 against the round-12 rules (only 1,415 voxels would change: gold kept) |

Do **not** save probabilities with `--npz` on the cluster: on 2026-12-18 one model's validation `.npz`/`.pkl` took
34 GB, filled the 500 GB quota and killed three trainings (resumed from `checkpoint_latest` with `CONT=--c`).

## Results (vs gold v10, mean Dice of classes 1-6, fold 5; paired differences over logs with 95 % bootstrap intervals)

| Model | Labels | vs gold | vs hand |
|---|---|---|---|
| ResEnc-L, nnFoundationCNN pretrained (baseline) | 2026-12-02 | 0.780 [0.717-0.843] | 0.707 |
| same, second run | 2026-12-18 | 0.780 (paired -0.000 [-0.005, +0.004]) | 0.708 |
| Primus-M, OpenMind MAE pretrained | 2026-12-02 | 0.768 (paired -0.013 [-0.022, -0.005]) | 0.708 |
| Primus-M, OpenMind MAE pretrained | 2026-12-18 | 0.767 | 0.707 |
| ensemble baseline + Primus-M | 2026-12-02 | 0.777 (paired -0.003 [-0.011, +0.003]) | 0.709 |
| ResEnc-L baseline, retrained | 2026-12-18 | 0.776 (vs the second run -0.004 [-0.013, +0.003]; DUB_37 bark) | 0.706 |
| ensemble of the two ResEnc-L runs | 2026-12-18 | 0.779 (vs the first run +0.003 [-0.001, +0.008]) | 0.708 |
| ensemble ResEnc-L + Primus-M | 2026-12-18 | 0.774 (vs the CNN pair -0.004 [-0.010, +0.000]) | 0.709 |

Two runs of the same CNN on the same labels differ by 0.004 (gold mean), nearly all of it bark on DUB_37 (a sparse-bark
log: one run predicts 30-45 % less bark there). The round-12 label refinement (2026-12-02 -> 2026-12-18) does not move
the benchmark beyond that. Primus-M is 0.012 below the CNN against gold (bark, crack, insect) and equal against the hand
labels; no ensemble is significantly better than one CNN.

Added 2026-12-22 (paper-style means from scripts/paper/make_tables.py, which average a class over the logs that have it;
`summ.py` prints a different hand mean):

| Model | Labels | vs gold | vs hand |
|---|---|---|---|
| Primus-V3-S from scratch, 1,000 epochs (69 h) | 2026-12-18 | 0.775 (vs CNN run 1 -0.001 [-0.010, +0.008]) | 0.748 (+0.009 [+0.005, +0.013], 5/0) |
| ensemble CNN + Primus-M + Primus-V3-S | 2026-12-18 | 0.777 (+0.001) | 0.746 (+0.007 [+0.004, +0.009], 5/0) |

Second Primus-V3-S run (job 22617, `RES=~/v2/replica`) started 2026-12-22, then its score (22618) and the ensemble of the
two runs (22619).
