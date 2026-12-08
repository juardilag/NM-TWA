#!/bin/bash
# Fig. 2 time-step check: every curve at dt = 0.005 (dt_check.py), one task per curve.
#SBATCH --job-name=f2dt
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --array=0-5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/dt_%a.out
set -euo pipefail
cd "$HOME/twax_run/NM-TWA-paper/results_A"
mkdir -p logs data
export PYTHONPATH=.:..:$HOME/twax_run
source $HOME/envs/fdr/bin/activate
python dt_check.py --point "$SLURM_ARRAY_TASK_ID"
