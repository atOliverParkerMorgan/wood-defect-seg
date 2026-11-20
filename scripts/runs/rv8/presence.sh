#!/bin/bash
# Round 6: bark presence features (round6_presence.py), ITEMS = "mode:case ..." 4 at a time on one exclusive cpu node.
#SBATCH --job-name=rv8-pres
#SBATCH --partition=cpu
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/rv8/code/src
export PY=$(poetry env info -p)/bin/python
echo $ITEMS | tr " " "\n" | xargs -P 4 -I{} sh -c "m=\$(echo {} | cut -d: -f1); c=\$(echo {} | cut -d: -f2); \"\$PY\" ~/rv8/code/scripts/review2/round6_presence.py \$m \$c ~/rv8/presence > ~/rv8/logs/pres_\$m_\$c.log 2>&1; tail -1 ~/rv8/logs/pres_\$m_\$c.log"
echo "all done $(date)"
