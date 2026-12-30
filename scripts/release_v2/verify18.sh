#!/bin/bash
#SBATCH --job-name=v2-verify
#SBATCH --partition=serial
#SBATCH --time=00:20:00
#SBATCH --mem=30G
#SBATCH --cpus-per-task=2
#SBATCH --output=/home/morgaoli/v2/logs/%x_%j.log
~/venvs/nnunet-master/bin/python ~/v2/run/verify18.py $CASES
