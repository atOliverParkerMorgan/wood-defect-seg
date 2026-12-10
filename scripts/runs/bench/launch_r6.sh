#!/bin/bash
# Round 6 GPU campaign, after the release 2026-11-18 exists (run on the login node; it only submits):
#   build Dataset012 (cpu, 2 workers) -> b01 (a100_40, 1000 ep)
#                                     -> b05 prep (like nnssl) -> b05 (a100_80, 300 ep) and b05c (a100_80, from scratch)
set -euo pipefail
cd ~/wood-defect-seg
C=$HOME/bench/code_8c7e55e
test -d data/release/final_labels_2026-11-18/logs && test -d data/raw/labels_final_v8
B=$(BENCH_CODE=$C RELEASE=data/release/final_labels_2026-11-18 GOLD=data/raw/labels_final_v8 NP=2 \
    sbatch --parsable --export=ALL $C/scripts/benchmark/build_dataset.sh)
T1=$(EXP=b01_resenc_wood BENCH_CODE=$C sbatch --parsable --export=ALL --dependency=afterok:$B --array=5 $C/scripts/benchmark/train.sh)
P=$(sbatch --parsable --dependency=afterok:$B ~/bench/run/b05_prep.sh)
T5=$(TR=PretrainedTrainer_300ep sbatch --parsable --export=ALL --dependency=afterok:$P ~/bench/run/b05_train.sh)
T5c=$(TR=PretrainedTrainer SCRATCH=1 sbatch --parsable --export=ALL --dependency=afterok:$P --job-name=b05c-train ~/bench/run/b05_train.sh)
echo "build $B; b01 $T1; b05 prep $P; b05 $T5; b05c $T5c"
