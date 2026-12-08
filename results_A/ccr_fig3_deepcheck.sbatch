#!/bin/bash
# Fig. 3 thermal marker at N = 1e8, delta = 1e-3, one setting changed per task
# (python fig3_deep_point_check.py --list).
#SBATCH --job-name=f3deep
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/f3deep_%a.out
set -euo pipefail
cd "$HOME/twax_run/NM-TWA-paper/results_A"
mkdir -p logs data
export PYTHONPATH=$HOME/twax_run:.:..
source $HOME/envs/fdr/bin/activate
python -c "import jax; print(jax.devices(), flush=True)"
python fig3_deep_point_check.py --variant "$SLURM_ARRAY_TASK_ID"
