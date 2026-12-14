#!/bin/bash
# Fig. 3: all NM-TWA points with the rotation step of twax 71a7cca (same keys and settings as before).
#   0-43   inset point i at dt = 0.005 (drawn), 0.01 and 0.02 (time-step check)
#   44-69  main-panel points at dt = 0.02 (drawn) and 0.01 (check)
#   70-75  the two smallest delta of the cases with the atomic bath: dt = 0.02; dt = 0.01 with
#          tau_mem = 1000 (drawn), and the same with the noise period 4x the run
#   76-79  memory cutoff at T = 2 omega_z, delta = 1e-3 (fig3_deep_point_check.py)
#SBATCH --job-name=rotf3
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
#SBATCH --array=0-79
#SBATCH --output=logs/rotf3_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:${TWAX_SRC:-$HOME/twax_71a7cca/src} XLA_PYTHON_CLIENT_PREALLOCATE=false
python -c "import jax, twax; d=jax.devices(); print(d, twax.__file__); assert d[0].platform==\"gpu\""
i=$SLURM_ARRAY_TASK_ID
if [ $i -lt 44 ]; then
  for dt in 0.005 0.01 0.02; do python figure_3.py --inset-point $i --dt $dt; done
elif [ $i -lt 70 ]; then
  P=(8 9 10 11 12 13 24 25 26 27 28 29 40 41 42 43 44 45 46 47 56 57 58 59 60 61)
  for dt in 0.02 0.01; do python figure_3.py --point ${P[$((i - 44))]} --dt $dt; done
elif [ $i -lt 76 ]; then
  P=(14 15 30 31 62 63); p=${P[$((i - 70))]}
  python figure_3.py --point $p
  export F3_BATCH=20
  python figure_3.py --point $p --dt 0.01 --mem-time 1000
  TWAX_NOISE_PAD=4 python figure_3.py --point $p --dt 0.01 --mem-time 1000
else
  python fig3_deep_point_check.py --variant $((i - 76))
fi
echo "=== DONE $i ==="
