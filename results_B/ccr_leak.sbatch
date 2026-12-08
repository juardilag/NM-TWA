#!/bin/bash
# Why does a_x at the superradiant lower polariton sit at T_eff ~ 4T (chi''/S = 0.38
# vs tanh 0.93)? Zero-point leakage test + ad hoc noise correction (2026-11-06).
# Same settings as c030ax_base (ccr_conv030.sbatch), 4 seeds per arm:
#   leak_N256/512/1024  N scan: mode coupling of fluctuations ~1/sqrt(N), so leakage
#                       should fade and T_eff -> T as N grows (N -> inf = linear theory)
#   leak_cl             classical noise: Gibbs is stationary, ratio must be w/2T
#   leak_nf05, leak_nf0 AD HOC: noise x0.5 / x0 in |w| in [0.85, 1.10] around w_- = 0.97
#SBATCH --job-name=fdrleak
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
#SBATCH --array=0-23
#SBATCH --output=logs/leak_%a.out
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
#     N     stem        extra
CFG=(
  "256   leak_N256   "
  "512   leak_N512   "
  "1024  leak_N1024  "
  "128   leak_cl     --classical"
  "128   leak_nf05   --noise-factor 0.85 1.10 0.5"
  "128   leak_nf0    --noise-factor 0.85 1.10 0.0"
)
read -r N STEM EXTRA <<<"${CFG[$((i / 4))]}"
NAME="${STEM}_s${S}"
[[ -f "data/${NAME}.npz" ]] && { echo "have data/${NAME}.npz"; exit 0; }

MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BATCH=$(python -c "
ceil = 4.38e6 * $MEM_MB / 12227 * 0.8
print(max(8, min(1000, int(ceil / (($TP + 500) / 0.2) / max(1.0, $N / 64)))))")
echo "GPU ${MEM_MB} MiB -> N=$N extra='$EXTRA' T=0.3 seed=$S batch=$BATCH -> $NAME"

python run.py --where spin --probe cavity --phase superradiant --only equilibrium \
    --temp 0.3 --omega-c 2 --N "$N" --eps 0.2 --window 500 --tau-max 400 \
    --w-max 3 --dt 0.01 --mem-time 60 --seed "$S" $EXTRA \
    --n-traj "$NT" --batch "$BATCH" --t-p "$TP" --out "data/${NAME}.npz"
