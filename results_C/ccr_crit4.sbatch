#!/bin/bash
# Critical drive, finite-size test (eps 0.3, t = 3200): N = 16 and 64 at Omega = 1.3, 1.6,
# 2.3, 3.4 (NM-TWA high, high, accurate, high at N = 32); HEOM then NM-TWA, crit_T3200.
#SBATCH --job-name=crit4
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
#SBATCH --array=0-7
#SBATCH --output=logs/crit4_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/envs/fdr/bin/activate
export PYTHONPATH=$HOME/keldax_lmgx/src:.:.. XLA_PYTHON_CLIENT_PREALLOCATE=false DS=1.0
python -c "import jax; d=jax.devices()[0]; print(d); assert d.platform == 'gpu'"
python - <<PY
import os, numpy as np, delta_scan as d
i = $SLURM_ARRAY_TASK_ID
N = (16, 64)[i // 4]
ws = [(1.3, 1.6, 2.3, 3.4)[i % 4]]
d.OUT = os.path.join(d.OUT, "crit_T3200"); os.makedirs(d.OUT, exist_ok=True)
d.T_CRIT = 3200.0
d.heom(N, 0.3, ws)
d.twa(N, 0.3, ws)
PY
