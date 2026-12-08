#!/bin/bash
# App. D wrap-around check (rerun 2026-11-08 with keldax; the 2026-10-30 twax results
# were lost): the deepest Fig. 3 points, at figure_3.DEEP, with the noise synthesised
# on a period 1x (tasks 0-5) and 4x (tasks 6-11) the run (KELDAX_NOISE_PAD), same code
# and keys, so the pair differs only in the noise period. Files: *_dt0.01_mem1000.npy
# and *_dt0.01_mem1000_pad4.npy in ~/keldax_pad/NM-TWA-paper/results_A/data.
#SBATCH --job-name=f3pad
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --array=0-11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --exclude=cpn-d01-35
#SBATCH --output=logs/f3pad_%a.out
set -euo pipefail
cd "$HOME/keldax_pad/NM-TWA-paper/results_A"
export PYTHONPATH=$HOME/keldax_pad/src:.:..
source $HOME/envs/fdr/bin/activate
python -c "import jax; assert jax.devices()[0].platform == 'gpu', jax.devices()"
export F3_BATCH=${F3_BATCH:-20}
POINTS=(14 15 30 31 62 63)
i=$SLURM_ARRAY_TASK_ID
if [ "$i" -ge 6 ]; then export KELDAX_NOISE_PAD=4; i=$((i - 6)); else export KELDAX_NOISE_PAD=1; fi
python figure_3.py --point ${POINTS[$i]} --dt 0.01 --mem-time 1000
