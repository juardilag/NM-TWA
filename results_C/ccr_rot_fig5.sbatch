#!/bin/bash
# Fig. 5 and Table I: all NM-TWA points (rot_points.txt: run length, arm, N, Delta_s, Omega) with the
# rotation step of twax 71a7cca. Same seed and settings as before; HEOM, Redfield and Lindblad are not rerun.
#SBATCH --job-name=rotf5
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --exclude=cpn-d01-35
#SBATCH --constraint="A100|L40S|H100|V100|A40"
#SBATCH --array=0-20
#SBATCH --output=logs/rotf5_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:${TWAX_SRC:-$HOME/twax_71a7cca/src} XLA_PYTHON_CLIENT_PREALLOCATE=false
python -c "import jax, twax; d=jax.devices(); print(d, twax.__file__); assert d[0].platform==\"gpu\""
i=$SLURM_ARRAY_TASK_ID
export DS=1.0 TWA_BATCH=500   # 32 in the earlier runs: other random numbers, same statistics
python - <<PY
import os, delta_scan as d
root = d.OUT
for k, line in enumerate(open("rot_points.txt")):
    T, arm, N, S, W = line.split()
    # dTWA sampling replaces the sampler of the process, so it has a task of its own
    if (20 if arm == "twad" else k % 20) != $i:
        continue
    d.DS, d.T_CRIT = float(S), float(T)
    d.OUT = os.path.join(root, f"crit_T{T}"); os.makedirs(d.OUT, exist_ok=True)
    d.twa(int(N), 0.3, [float(W)], discrete=arm == "twad")
PY
echo "=== DONE $i ==="
