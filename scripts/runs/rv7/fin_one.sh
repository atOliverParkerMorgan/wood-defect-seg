#!/bin/bash
# One item of rv7_fin.sh: L<n> = position n of CASES through rv7_log.sh, G<n> = gold part n through rv7_gold.sh.
k=$1; n=${k#?}; mkdir -p ~/rv7/logs/fin
if [ "${k:0:1}" = L ]; then SLURM_ARRAY_TASK_ID=$n bash ~/rv7/run/rv7_log.sh > ~/rv7/logs/fin/log_$n.log 2>&1
else SLURM_ARRAY_TASK_ID=$n bash ~/rv7/run/rv7_gold.sh > ~/rv7/logs/fin/gold_$n.log 2>&1; fi
s=$?; echo "item $k exit $s"; exit $s
