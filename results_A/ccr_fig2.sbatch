#!/bin/bash
# Fig. 2 main curves: one task per (panel, coupling), order of figure_2.curves().
#SBATCH --job-name=f2curves
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --array=0-2,6-11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/f2_%a.out
set -euo pipefail
cd "$HOME/twax_run/NM-TWA-paper/results_A"
mkdir -p logs data
export PYTHONPATH=$HOME/twax_run:.:..
source $HOME/envs/fdr/bin/activate
python figure_2.py --point "$SLURM_ARRAY_TASK_ID"
