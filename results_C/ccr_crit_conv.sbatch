#!/bin/bash
# Critical drive, N = 64, eps 0.3: run length 6400 vs 3200 for HEOM and NM-TWA at four drive
# frequencies (tasks 0-3, data crit_T6400/), and HEOM hierarchy depth 4 vs 3 at Omega = 3U (task 4, data crit_L4/).
#SBATCH --job-name=critconv
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=36:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/critconv_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/envs/fdr/bin/activate
export PYTHONPATH=$HOME/keldax_lmgx/src:.:.. XLA_PYTHON_CLIENT_PREALLOCATE=false DS=1.0
python -c "import jax; d=jax.devices()[0]; print(d); assert d.platform == 'gpu'"
python - <<PY
import os, delta_scan as d
i = $SLURM_ARRAY_TASK_ID
if i < 4:
    w = [0.4, 1.6, 3.0, 3.8][i]
    d.OUT = os.path.join(d.OUT, "crit_T6400"); os.makedirs(d.OUT, exist_ok=True)
    d.T_CRIT = 6400.0
    d.heom(64, 0.3, [w])
    d.twa(64, 0.3, [w])
else:
    d.OUT = os.path.join(d.OUT, "crit_L4"); os.makedirs(d.OUT, exist_ok=True)
    d.T_CRIT = 3200.0
    d.heom(64, 0.3, [3.0], L=4)
PY
