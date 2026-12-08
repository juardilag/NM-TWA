#!/bin/bash
# Three temperatures that make the tsweep appendix panel evenly sampled.
#
# WHY THESE THREE. The panel's abscissa is w/2T and the gap frequency does not depend
# on temperature, so x = w_+/2T exactly (w_+ = 4.305, measured consistently across
# every existing rung). Equal spacing in log x is therefore equal spacing in log T,
# nothing more. The four tsw_* runs already have it -- T = 1.2, 0.6, 0.3, 0.15 halves
# each step, giving 0.302, 0.301, 0.302 decades -- and it is the three matchx_* runs
# at T = 1.045, 0.385, 0.267 that break it, landing at 0.061, 0.241, 0.193, 0.108,
# 0.051, 0.251. Those were chosen to tile the axis, not to tile it evenly.
#
# The missing points are the geometric means, T/sqrt(2):
#
#   T = 0.8485 -> w/2T =  2.537
#   T = 0.4243 -> w/2T =  5.073
#   T = 0.2121 -> w/2T = 10.147
#
# Interleaved with the existing four that gives seven points spaced 0.1505 decades
# apart, identical to four significant figures.
#
# EVERYTHING ELSE IS COPIED FROM tsw_T030_tp4800, not re-derived: t_p = 4800,
# window = 500, tau_max = 80 (hence eta = 2.5/80 = 0.03125), eps = 0.5, N = 128,
# 8000 trajectories, w_max = 8, and omega_c = 2. That last one is not in the older
# npz files -- they predate run.py saving it -- but the README fixes it at 2 for the
# spin-bath gap cells, and the measured w_+ = 4.30 confirms it: at omega_c = 1 the
# gap sits at 4.11. Getting it wrong would put these points on a different curve.
#SBATCH --job-name=fdrtsw
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/tsw_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate

TEMPS=( 0.8485 0.4243 0.2121 )
STEMS=( tsw_T0849_tp4800 tsw_T0424_tp4800 tsw_T0212_tp4800 )
SED=( 101 202 303 404 )
i=$SLURM_ARRAY_TASK_ID
TEMP=${TEMPS[$((i / 4))]}
STEM=${STEMS[$((i / 4))]}
S=${SED[$((i % 4))]}
TP=4800; WIN=500; TAU=80; DTAU=0.2; WMAX=8.0; EPS=0.5; WC=2; N=128
NT=${FDR_NTRAJ:-8000}
NAME="${STEM}_s${S}"

MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BATCH=$(python -c "
ceil = 4.38e6 * $MEM_MB / 12227 * 0.8
print(max(8, min(1000, int(ceil / (($TP + $WIN) / $DTAU) / max(1.0, $N / 64)))))")
echo "GPU ${MEM_MB} MiB -> spin/sx/superradiant T=$TEMP w_c=$WC t_p=$TP seed=$S batch=$BATCH -> $NAME"

python run.py --where spin --probe sx --phase superradiant --only equilibrium \
    --temp "$TEMP" --omega-c "$WC" --N "$N" --eps "$EPS" \
    --window "$WIN" --tau-max "$TAU" --d-tau "$DTAU" \
    --w-max "$WMAX" --seed "$S" \
    --n-traj "$NT" --batch "$BATCH" --t-p "$TP" --out "data/${NAME}.npz"
