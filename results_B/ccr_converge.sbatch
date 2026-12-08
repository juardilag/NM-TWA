#!/bin/bash
# Convergence checks of Fig. 4 (2026-10-29).
#  0-3   superradiant cavity-bath cell (t030_ucavs) at dt = 0.0025: is its ratio
#        that of the converged state? (order parameter drifts with dt)
#  4-7   inset point T = 0.3 (tsw_T030) with the pulse halved, eps 0.25: linearity
#  8-11  cavity bath, sigma^x, superradiant (t030_ucsxs) with eps 0.25: is the
#        negative chi'' at 5.35 w0 linear response?
#  12-13 noiseless order-parameter drift at dt = 0.0025 and 0.00125
#SBATCH --job-name=fdrconv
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
#SBATCH --array=0-13
#SBATCH --output=logs/fdrconv_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:$HOME/twax_f3dt
I=$SLURM_ARRAY_TASK_ID
SED=( 101 202 303 404 )
N=128; NT=8000; TP=4800
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BATCH=$(python -c "
ceil = 4.38e6 * $MEM_MB / 12227 * 0.8
print(max(8, min(1000, int(ceil / (($TP + 500) / 0.2) / max(1.0, $N / 64)))))")
if (( I < 4 )); then S=${SED[$I]}; BATCH=$(( BATCH / 5 > 8 ? BATCH / 5 : 8 ))  # noise length grows as 1/dt
  python run.py --where cavity --phase superradiant --only equilibrium --N $N --temp 0.30 \
    --t-p $TP --window 500 --tau-max 400 --w-max 3 --seed $S --dt 0.0025 \
    --n-traj $NT --batch $BATCH --out data/t030_ucavs_dt00025_s${S}.npz
elif (( I < 8 )); then S=${SED[$((I-4))]}
  python run.py --where spin --probe sx --phase superradiant --only equilibrium --temp 0.30 \
    --omega-c 2 --N $N --eps 0.25 --window 500 --tau-max 80 --d-tau 0.2 --w-max 8 \
    --t-p $TP --seed $S --n-traj $NT --batch $BATCH --out data/tsw_T030_tp4800_eps025_s${S}.npz
elif (( I < 12 )); then S=${SED[$((I-8))]}
  python run.py --where cavity_sx --probe sx --phase superradiant --only equilibrium --temp 0.30 \
    --omega-c 1 --N $N --eps 0.25 --w-max 8 --tau-max 80 --t-p $TP \
    --seed $S --n-traj $NT --batch $BATCH --out data/t030_ucsxs_tp4800_eps025_s${S}.npz
else DTS=( 0.0025 0.00125 )
  python relaxation.py --phase superradiant --t-end 8000 --n-traj 500 --batch $(( I == 12 ? 50 : 25 )) \
    --seed 707 --mem 60 --noiseless --dt "${DTS[$((I-12))]}"
fi
