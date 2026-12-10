#!/bin/bash
# One exclusive node runs all probe tasks of one kind (log 0-30 or gold 0-20), 4 at a time.
#SBATCH --job-name=fr-frag
#SBATCH --partition=cpu
#SBATCH --time=12:00:00
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/final_run/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONPATH=$PWD/src
KIND=$1; N=$2
PY=$(poetry env info -p)/bin/python
seq 0 $((N-1)) | xargs -P 4 -I{} sh -c "if [ -s ~/final_run/frag_probe/done_${KIND}_{} ]; then exit 0; fi; $PY ~/final_run/frag_probe.py $KIND {} > ~/final_run/logs/frag_${KIND}_{}.out 2>&1 && echo ok > ~/final_run/frag_probe/done_${KIND}_{}"
echo "== frag $KIND done: $(ls ~/final_run/frag_probe/done_${KIND}_* | wc -l)/$N"
