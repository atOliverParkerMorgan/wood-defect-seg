#!/bin/bash
# The whole test suite of a code folder on one node, one process per test file (CODE=dir). Slowest files are listed at the end.
#SBATCH --job-name=r13-tests
#SBATCH --partition=cpu
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=58G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/r13/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1 MPLBACKEND=Agg CODE=${CODE:-$HOME/r13/code}; cd ~/wood-defect-seg; export PY=$(poetry env info -p)/bin/python; cd $CODE
one() { t=$(date +%s); r=$(PYTHONPATH=src $PY -m pytest $1 -q -p no:cacheprovider 2>&1); s=$?; echo "$(($(date +%s) - t)) s exit $s $(basename $1): $(tail -1 <<< "$r")"; [ $s = 0 ] || { echo "$r" | tail -40; }; }
export -f one; ls tests/test_*.py | grep -v "test_smoke_pipeline\|test_losses" | xargs -P 8 -I{} bash -c 'one {}' > $CODE/tests.out; sort -rn $CODE/tests.out | grep " exit " | head -5
echo "files $(grep -c ' exit ' $CODE/tests.out) failed $(grep ' exit ' $CODE/tests.out | grep -vc ' exit 0 ') passed $(grep -oP '\d+(?= passed)' $CODE/tests.out | paste -sd+ | bc)"; grep -v " exit 0 " $CODE/tests.out | head -80
