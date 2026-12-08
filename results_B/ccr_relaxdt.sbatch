#!/bin/bash
# Time-step check of the superradiant order-parameter drift (61 -> 23). The drift
# is unchanged by tau_mem 60/150, by classical noise and with no noise at all
# (ccr_relaxmem.sbatch), so it is deterministic. Rerun the noiseless case at
# dt = 0.005 and 0.02 to see whether it is integrator drift.
#SBATCH --job-name=relaxdt
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/relaxdt_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:$HOME/twax_f3dt
DTS=( 0.005 0.02 )
python relaxation.py --phase superradiant --t-end 8000 --n-traj 500 --batch 250 \
    --seed 707 --mem 60 --noiseless --dt "${DTS[$SLURM_ARRAY_TASK_ID]}"
