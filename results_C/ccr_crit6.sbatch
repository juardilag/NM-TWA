#!/bin/bash
# Critical drive N = 64, eps 0.3, t = 3200, additions to ccr_crit5:
#   0-1  HEOM + NM-TWA at Omega = 0.05, 0.1 (slow-drive end)
#   2-11 NM-TWA at the 0.05 offsets 0.15, 0.25, ..., 3.95 (smooth line)
#   12   NM-TWA with dTWA spin sampling (twad) at 1.6, 2.3, 3.8
#SBATCH --job-name=crit6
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
#SBATCH --array=0-12
#SBATCH --output=logs/crit6_%a.out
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
if i < 2:
    w = [(0.05, 0.1)[i]]
    d.heom(64, 0.3, w)
    d.twa(64, 0.3, w)
elif i < 12:
    off = np.round(np.arange(0.15, 3.96, 0.1), 2)
    d.twa(64, 0.3, [float(x) for x in off[i - 2::10]])
else:
    d.twa(64, 0.3, [1.6, 2.3, 3.8], discrete=True)
PY
