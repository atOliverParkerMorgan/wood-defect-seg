#!/bin/bash
# One item of rv6_fin.sh: L<n> = position n of CASES through rv6_log.sh, G<n> = gold part n through rv6_gold.sh.
k=$1; n=${k#?}; mkdir -p ~/rv6/logs/fin
if [ "${k:0:1}" = L ]; then SLURM_ARRAY_TASK_ID=$n bash ~/rv6/run/rv6_log.sh > ~/rv6/logs/fin/log_$n.log 2>&1
else SLURM_ARRAY_TASK_ID=$n bash ~/rv6/run/rv6_gold.sh > ~/rv6/logs/fin/gold_$n.log 2>&1; fi
s=$?; echo "item $k exit $s"; exit $s
