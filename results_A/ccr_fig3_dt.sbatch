#!/bin/bash
# Time-step convergence of Fig. 3 (dt = 0.02 under-resolves the high-frequency bath
# as s -> 2). Tasks 0-87: the 44 inset points (figure_3.inset_points()) at
# dt = 0.01 (tasks 0-43) and dt = 0.005 (44-87). Tasks 88-91: the thermal case at
# N = 1e8, delta = 2.3e-3 and 1e-3 (sampled points 30, 31), at dt = 0.01 and 0.005.
# Each point caches its own .npy under a _dt suffix, so a preempted task costs only itself.
#SBATCH --job-name=f3dt
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --array=0-91
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/f3dt_%a.out
set -euo pipefail
cd "$HOME/twax_f3dt/NM-TWA-paper/results_A"
mkdir -p logs data
export PYTHONPATH=$HOME/twax_f3dt:.:..
source $HOME/envs/fdr/bin/activate
python -c "import keldax; print(keldax.__file__, flush=True)"
python -c "import jax; print(jax.devices(), flush=True)"
t=$SLURM_ARRAY_TASK_ID
if [ "$t" -lt 88 ]; then
  dt=$([ "$t" -lt 44 ] && echo 0.01 || echo 0.005)
  python figure_3.py --inset-point $((t % 44)) --dt "$dt"
else
  k=$((t - 88))
  dt=$([ "$k" -lt 2 ] && echo 0.01 || echo 0.005)
  python figure_3.py --point $((30 + k % 2)) --dt "$dt"
fi
