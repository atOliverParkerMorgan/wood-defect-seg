# The benchmark (Dataset012_WoodBench)

Data: the 21 gold parts and the 31 logs of the release that `configs/versions.json` names as current
(Dataset012 was built from release 2026-11-18 and gold v8); `RELEASE=` and `GOLD=` choose others. Folds (`gen-splits --benchmark`): 0-4 leave one gold log out with all 31
logs in training; 5 is the official split, train on the 31 logs and test on all 21 gold parts. Plans are
Dataset011's (ResEnc-L), so every arm sees the same preprocessed data.

Arms (`experiments/b0*`): b01 ResEnc-L with the wood recipe, b02 ResEnc-L as vanilla nnU-Net, b03 PrimusV2-M and
b04 Primus-M with the wood recipe (`architecture:` in training.yaml; `training/nnunet_trainer_arch.py`). All 1000
epochs. Smoke tests: `smoke_resenc`, `smoke_primus_v2m` (2 epochs).

1. `sbatch scripts/benchmark/build_dataset.sh` (CPU, hours: preprocessing ~56 GB).
2. `EXP=b01_resenc_wood sbatch --array=5 scripts/benchmark/train.sh` (one arm, official split; `--array=0-5%3`
   for all folds). Ask before GPU campaigns (CLAUDE.md).
3. `sbatch scripts/benchmark/score.sh`: every model's held-out predictions against the gold, with
   `evaluation/benchmark.py` (Dice / surface Dice / clDice per class and log, mean over the logs that have the class,
   insect detection F1, bootstrap intervals over logs) -> `results/bench/*.json` and a table.

Caveat: the 31 logs' labels come from models trained on the gold logs (the teacher), so a model trained on them has
seen the gold logs' annotation style indirectly. Report it with every number on the official split.
