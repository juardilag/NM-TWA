#!/bin/bash
# Fig. 4 convergence at the figure's own temperature, T = 0.3 (2026-11-06).
#
# WHY. App. D's dt / memory-cutoff / N checks (lim_*, nscan_*) were made at
# T = 0.6, but Fig. 4 is at T = 0.3, so they are re-measured at T = 0.3. The pulse check already exists
# at T = 0.3 (tsw_T030_tp4800_eps025).
#
# SAME-CODE BASE ARMS. The production cells were made before the twax -> keldax
# rename; every arm here, base included, runs on the current keldax, so a shift
# between arms is the knob and not a code difference (as lim_base did at T = 0.6).
#
#  0-15  sigma^x at w_+ (the eq:gap cell, tsw_T030_tp4800 settings):
#        c030_base, c030_dt0005, c030_mem150, c030_N256
#  16-23 a_x at the lower polariton (the cell that misses the FDR, t030_uspcs settings):
#        c030ax_base, c030ax_dt0005 -- is 0.38 an integrator error?
#SBATCH --job-name=fdrc030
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
#SBATCH --array=0-23
#SBATCH --output=logs/c030_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:$HOME/keldax_conv030/src
python -c "import jax, keldax; print(jax.devices(), keldax.__file__)"

SED=( 101 202 303 404 )
i=$SLURM_ARRAY_TASK_ID
S=${SED[$((i % 4))]}
TP=4800; NT=8000
#      dt     mem  N    stem
CFG=(
  "0.01   60   128  c030_base"
  "0.005  60   128  c030_dt0005"
  "0.01  150   128  c030_mem150"
  "0.01   60   256  c030_N256"
  "0.01   60   128  c030ax_base"
  "0.005  60   128  c030ax_dt0005"
)
read -r DT MEM N STEM <<<"${CFG[$((i / 4))]}"
NAME="${STEM}_s${S}"
[[ -f "data/${NAME}.npz" ]] && { echo "have data/${NAME}.npz"; exit 0; }

MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BATCH=$(python -c "
ceil = 4.38e6 * $MEM_MB / 12227 * 0.8
print(max(8, min(1000, int(ceil / (($TP + 500) / 0.2) / max(1.0, $N / 64)))))")
echo "GPU ${MEM_MB} MiB -> dt=$DT mem=$MEM N=$N T=0.3 seed=$S batch=$BATCH -> $NAME"

if (( i < 16 )); then
  python run.py --where spin --probe sx --phase superradiant --only equilibrium \
      --temp 0.3 --omega-c 2 --N "$N" --eps 0.5 --window 500 --tau-max 80 --d-tau 0.2 \
      --w-max 8.0 --dt "$DT" --mem-time "$MEM" --seed "$S" \
      --n-traj "$NT" --batch "$BATCH" --t-p "$TP" --out "data/${NAME}.npz"
else
  python run.py --where spin --probe cavity --phase superradiant --only equilibrium \
      --temp 0.3 --omega-c 2 --N "$N" --eps 0.2 --window 500 --tau-max 400 \
      --w-max 3 --dt "$DT" --mem-time "$MEM" --seed "$S" \
      --n-traj "$NT" --batch "$BATCH" --t-p "$TP" --out "data/${NAME}.npz"
fi
