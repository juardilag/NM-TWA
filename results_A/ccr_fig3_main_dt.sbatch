#!/bin/bash
# Time-step check of the Fig. 3 main panel (2026-11-16): every N = 1e8
# marker that the figure draws at dt = 0.02 (both_T0 d00-d05, both_T2 d00-d05, markov
# d00-d07, no_loss d00-d05), rerun at dt = 0.01 with the same memory cutoff. Files:
# *_dt0.01.npy in ~/keldax_rev/NM-TWA-paper/results_A/data, compared with the dt = 0.02 cache.
#SBATCH --job-name=f3mdt
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --array=0-25
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --exclude=cpn-d01-35
#SBATCH --output=logs/f3mdt_%a.out
set -euo pipefail
cd "$HOME/keldax_rev/NM-TWA-paper/results_A"
mkdir -p logs data
export PYTHONPATH=$HOME/keldax_rev/src:.:..
source $HOME/envs/fdr/bin/activate
python -c "import jax; assert jax.devices()[0].platform == 'gpu', jax.devices()"
export F3_BATCH=${F3_BATCH:-20}
POINTS=(8 9 10 11 12 13 24 25 26 27 28 29 40 41 42 43 44 45 46 47 56 57 58 59 60 61)
python figure_3.py --point ${POINTS[$SLURM_ARRAY_TASK_ID]} --dt 0.01
