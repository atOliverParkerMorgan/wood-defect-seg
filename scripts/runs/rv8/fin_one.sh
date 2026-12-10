#!/bin/bash
# One item of rv8_fin.sh: L<n> = position n of CASES through rv8_log.sh, G<n> = gold part n through rv8_gold.sh.
k=$1; n=${k#?}; mkdir -p ~/rv8/logs/fin
if [ "${k:0:1}" = L ]; then SLURM_ARRAY_TASK_ID=$n bash ~/rv8/run/rv8_log.sh > ~/rv8/logs/fin/log_$n.log 2>&1
else SLURM_ARRAY_TASK_ID=$n bash ~/rv8/run/rv8_gold.sh > ~/rv8/logs/fin/gold_$n.log 2>&1; fi
s=$?; echo "item $k exit $s"; exit $s
