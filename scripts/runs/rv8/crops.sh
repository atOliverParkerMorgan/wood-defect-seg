#!/bin/bash
# crops_at.py for JOBS = "labels|case|out|pts ..." (pts comma-joined with +), one exclusive cpu node.
#SBATCH --job-name=rv8-crops
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$HOME/rv8/code/src
export PY=$(poetry env info -p)/bin/python
mkdir -p ~/rv8/crops
echo $JOBS | tr " " "\n" | xargs -P 3 -I{} bash -c "IFS=\"|\" read l c o p <<< \"{}\"; \"\$PY\" ~/rv8/code/scripts/review2/crops_at.py \$l \$c ~/rv8/crops/\$o.npz \$(echo \$p | tr + \" \")" 
echo "all done $(date)"
