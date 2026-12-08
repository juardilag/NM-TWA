#!/bin/bash
# Sub-critical drive (DS=0.5), N = 64, eps 0.3: Redfield, one-period multipliers, Lindblad (delta_scan.py cpu).
#SBATCH --job-name=subc
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/subc_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=$HOME/keldax_lmgx/src:.:.. JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 NPROC=24 DS=0.5

W=$(python -c "import numpy as np; w=np.concatenate([[0.05], np.round(np.arange(0.1, 6.01, 0.1), 2), np.round(np.arange(6.25, 8.01, 0.25), 2)]); print(' '.join(f'{x:g}' for x in w[$SLURM_ARRAY_TASK_ID::8]))")
python delta_scan.py cpu 64 0.3 $W
