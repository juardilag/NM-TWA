#!/bin/bash
# Critical drive, N = 64, eps 0.3, slow end 0.05 and 0.1: Redfield, one-period multipliers, Lindblad (DS=1 delta_scan.py cpu).
#SBATCH --job-name=crit6c
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0
#SBATCH --output=logs/crit6c_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=$HOME/keldax_lmgx/src:.:.. JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 NPROC=24 DS=1.0

W="0.05 0.1"
python delta_scan.py cpu 64 0.3 $W
