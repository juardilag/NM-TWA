#!/bin/bash
# Fig. 3 inset from NM-TWA: one task per (s, delta) point (figure_3.inset_points()).
#
# One task per sampled point, in the order of figure_3.sampled_points()
# (`python figure_3.py --list`). Each point caches its own .npy, so a preempted
# scavenger task costs only itself.
#SBATCH --job-name=f3inset
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --array=0-23
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/f3inset_%a.out
set -euo pipefail
cd "$HOME/twax_run/NM-TWA-paper/results_A"
mkdir -p logs data
export PYTHONPATH=$HOME/twax_run:.:..
source $HOME/envs/fdr/bin/activate
python -c "import jax; print(jax.devices(), flush=True)"
python figure_3.py --inset-point "$SLURM_ARRAY_TASK_ID"
