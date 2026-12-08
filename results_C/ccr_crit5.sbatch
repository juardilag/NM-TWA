#!/bin/bash
# Critical drive for the paper, N = 64, eps 0.3, t = 3200 (ccr_crit4: NM-TWA error falls with N).
# HEOM on the 0.2 U grid plus 0.9-1.7 every 0.1 (N = 64 resonances 0->2 1.23, 1->3 1.55),
# one point per task (cached ones skip); NM-TWA on the full 0.1 U grid, spread over the tasks.
#SBATCH --job-name=crit5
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
#SBATCH --array=0-24
#SBATCH --output=logs/crit5_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/envs/fdr/bin/activate
export PYTHONPATH=$HOME/keldax_lmgx/src:.:.. XLA_PYTHON_CLIENT_PREALLOCATE=false DS=1.0
python -c "import jax; d=jax.devices()[0]; print(d); assert d.platform == 'gpu'"
python - <<PY
import os, numpy as np, delta_scan as d
i = $SLURM_ARRAY_TASK_ID
grid = np.round(np.arange(0.2, 4.01, 0.1), 2)
wh = sorted(set(np.round(np.arange(0.2, 4.01, 0.2), 2)) | {0.9, 1.1, 1.3, 1.5, 1.7})
assert len(wh) == 25
d.OUT = os.path.join(d.OUT, "crit_T3200"); os.makedirs(d.OUT, exist_ok=True)
d.T_CRIT = 3200.0
d.heom(64, 0.3, [float(wh[i])])
d.twa(64, 0.3, [float(x) for x in grid[i::25]])
PY
