#!/bin/bash
# Critical drive N = 64, eps 0.3, t = 3200, beyond Omega = 4U (towards the undriven limit):
#   HEOM at 4.5, 5, 5.5, 6, 7, 8 (tasks 0-5, one each);
#   NM-TWA at 4.1-6.0 every 0.1 and 6.25-8 every 0.25, spread over tasks 0-9.
#SBATCH --job-name=crit7
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-9
#SBATCH --output=logs/crit7_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/envs/fdr/bin/activate
export PYTHONPATH=$HOME/keldax_lmgx/src:.:.. XLA_PYTHON_CLIENT_PREALLOCATE=false DS=1.0
python -c "import jax; d=jax.devices()[0]; print(d); assert d.platform == 'gpu'"
python - <<PY
import os, numpy as np, delta_scan as d
i = $SLURM_ARRAY_TASK_ID
d.OUT = os.path.join(d.OUT, "crit_T3200"); os.makedirs(d.OUT, exist_ok=True)
d.T_CRIT = 3200.0
if i < 6:
    d.heom(64, 0.3, [(4.5, 5.0, 5.5, 6.0, 7.0, 8.0)[i]])
wt = np.concatenate([np.round(np.arange(4.1, 6.01, 0.1), 2), np.round(np.arange(6.25, 8.01, 0.25), 2)])
d.twa(64, 0.3, [float(x) for x in wt[i::10]])
PY
