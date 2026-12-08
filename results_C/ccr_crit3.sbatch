#!/bin/bash
# Critical drive at t = 3200 (steady state, ccr_crit2_len): eps 0.2, 0.3, N = 32,
# Omega 0.2-4.0 every 0.1 in 13 chunks of 3; HEOM then NM-TWA, cache data/delta_scan/crit_T3200.
#SBATCH --job-name=crit3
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
#SBATCH --array=0-25
#SBATCH --output=logs/crit3_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/envs/fdr/bin/activate
export PYTHONPATH=$HOME/keldax_lmgx/src:.:.. XLA_PYTHON_CLIENT_PREALLOCATE=false DS=1.0
python -c "import jax; d=jax.devices()[0]; print(d); assert d.platform == 'gpu'"
python - <<PY
import os, numpy as np, delta_scan as d
i = $SLURM_ARRAY_TASK_ID
eps = (0.2, 0.3)[i // 13]
ws = [float(x) for x in np.round(np.arange(0.2, 4.01, 0.1), 2)[i % 13::13]]
d.OUT = os.path.join(d.OUT, "crit_T3200"); os.makedirs(d.OUT, exist_ok=True)
d.T_CRIT = 3200.0
d.heom(32, eps, ws)
d.twa(32, eps, ws)
PY
