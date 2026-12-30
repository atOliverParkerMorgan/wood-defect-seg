#!/bin/bash
# one log at a time (laptop RAM): prep, galleries -> insect, shell diff, random crop sheet of added pieces
P=/tmp/claude-1000/s/268675288546/scratchpad/venv/bin/python
for c in "$@"; do
  echo "== $c $(date +%T)"
  $P prep.py $c && $P gal_log.py $c | tail -1 \
  && $P unroll.py $c >/dev/null && $P unroll.py $c ../npy/${c}_r12.npy _r12 >/dev/null && $P unroll_diff.py $c "" _r12 \
  && $P -c "import numpy as np; np.save('../npy/${c}_galadd_u8.npy', np.load('../npy/${c}_galadd.npy').astype(np.uint8))" \
  && $P pieces.py $c ../npy/${c}_galadd_u8.npy 1 ../npy/${c}_addpieces.npz | tail -1 \
  && $P pstats.py $c ../npy/${c}_addpieces.npz ../img/${c}_addpieces.csv >/dev/null \
  && LAB=../npy/${c}_lab.npy $P psheet.py $c ../npy/${c}_addpieces.npz ../img/${c}_addpieces.csv "cm3>=0.005" 10 add 5
done
echo ALLDONE
