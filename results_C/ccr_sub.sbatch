#!/bin/bash
# Sub-critical drive, field 2 (0.5U + 0.3U cos Omega t) S^x (below 2U throughout), N = 64,
# t = 3200, same grids as the critical scan (ccr_crit5-7): HEOM at 0.05, 0.1, 0.2-4.0 every
# 0.2 and 4.5, 5, 5.5, 6, 7, 8 (one per task); NM-TWA 0.05-6 every 0.05 and 6.25-8 every 0.25.
#SBATCH --job-name=sub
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
#SBATCH --array=0-27
#SBATCH --output=logs/sub_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/envs/fdr/bin/activate
export PYTHONPATH=$HOME/keldax_lmgx/src:.:.. XLA_PYTHON_CLIENT_PREALLOCATE=false DS=0.5
python -c "import jax; d=jax.devices()[0]; print(d); assert d.platform == 'gpu'"
python - <<PY
import os, numpy as np, delta_scan as d
i = $SLURM_ARRAY_TASK_ID
wh = [0.05, 0.1] + [float(x) for x in np.round(np.arange(0.2, 4.01, 0.2), 2)] + [4.5, 5.0, 5.5, 6.0, 7.0, 8.0]
assert len(wh) == 28
wt = np.concatenate([np.round(np.arange(0.05, 6.01, 0.05), 2), np.round(np.arange(6.25, 8.01, 0.25), 2)])
d.OUT = os.path.join(d.OUT, "crit_T3200"); os.makedirs(d.OUT, exist_ok=True)
d.T_CRIT = 3200.0
d.heom(64, 0.3, [wh[i]])
d.twa(64, 0.3, [float(x) for x in wt[i::28]])
PY
