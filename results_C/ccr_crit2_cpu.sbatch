#!/bin/bash
# Critical drive, N = 32: Redfield, one-period multipliers, Lindblad (DS=1 delta_scan.py cpu).
#SBATCH --job-name=crit2c
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/crit2c_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=$HOME/keldax_lmgx/src:.:.. JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 NPROC=24 DS=1.0
EPS=(0.05 0.1 0.2 0.3)
W=$(python -c "import numpy as np; print(' '.join(f'{x:g}' for x in np.round(np.arange(0.2, 4.01, 0.1), 2)))")
python delta_scan.py cpu 32 ${EPS[$SLURM_ARRAY_TASK_ID]} $W
