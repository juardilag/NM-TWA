#!/bin/bash
# Memory-cutoff check of the superradiant order parameter (2026-10-17).
# With the cavity bath the order parameter first reaches |<a_x>| ~ 61, the
# mean-field value with the static shift of the bath, then drifts to 23 over
# ~2e3/w0. Below 1/tau_mem the damping is truncated but the noise is not, so
# rerun relaxation.py at tau_mem = 60 (reference), 150 and 600 and see whether
# the drift moves with the cutoff. 500 trajectories suffice: all 20 batches of
# the production run drift identically.
#SBATCH --job-name=relaxmem
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=36:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/relaxmem_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:$HOME/twax_f3dt
MEMS=( 60.0001 150 600 60 60 )
CL=( "" "" "" "--classical" "--noiseless" )
M=${MEMS[$SLURM_ARRAY_TASK_ID]}
python relaxation.py --phase superradiant --t-end 8000 --n-traj 500 --batch 250 \
    --seed 707 --mem "$M" ${CL[$SLURM_ARRAY_TASK_ID]}
