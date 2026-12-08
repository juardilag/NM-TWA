#!/bin/bash
# The two deepest sampled points of every case with a memory bath, rerun at
# figure_3.DEEP (dt = 0.01, mem_time = 1000): at mem_time = 300 the kernel is
# truncated before the soft mode relaxes. Plot picks these files up by name.
#SBATCH --job-name=f3deeprun
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --array=0-11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/f3deeprun_%a.out
set -euo pipefail
cd "$HOME/twax_f3dt/NM-TWA-paper/results_A"
mkdir -p logs data
export PYTHONPATH=$HOME/twax_f3dt:.:..
source $HOME/envs/fdr/bin/activate
POINTS=(6 7 14 15 22 23 30 31 54 55 62 63)
python figure_3.py --point ${POINTS[$SLURM_ARRAY_TASK_ID]} --dt 0.01 --mem-time 1000
