#!/bin/bash
# What heats a_x at the superradiant lower polariton? (2026-11-07)
# ccr_leak.sbatch refuted zero-point leakage: classical noise also fails (ratio 0.56
# vs w/2T 1.62), it worsens with N, and removing the noise at w_- barely helps. C(tau)
# shows the mode almost undamped over 400. Local runs: <a_x^2>(t) keeps growing even
# from the mean-field start. Every run now also saves A_var(t). c030ax settings, 4 seeds:
#   d_mf        start at the SR mean-field minimum (no quench energy ~0.06 N)
#   d_mf_cl     same, classical noise: Gibbs is stationary -> ratio must be w/2T
#   d_mf_quiet  same, NO bath noise, same kernel: does A_var still grow? -> heating
#               from the dynamics (truncated-kernel anti-damping, integrator), not noise
#   d_mem150/300  kernel truncation (only checked on sigma^x so far)
#   d_ay        probe a_y (transverse, zero mean): estimator on a_x vs real heating
#   d_eps01     kick halved: linearity of the a_x response
#   d_a04       gamma x4: faster relaxation of the weakly damped mode
#   d_mf_tp19200  mean-field start, 4x longer wait: does A_var saturate, and where?
#SBATCH --job-name=fdrdiag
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
#SBATCH --array=0-35
#SBATCH --output=logs/diag_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:$HOME/keldax_conv030/src
python -c "import jax, keldax; d=jax.devices(); print(d, keldax.__file__); assert d[0].platform=='gpu'"

SED=( 101 202 303 404 )
i=$SLURM_ARRAY_TASK_ID
S=${SED[$((i % 4))]}
#     TP     stem           extra
CFG=(
  "4800   d_mf          --mf-start"
  "4800   d_mf_cl       --mf-start --classical"
  "4800   d_mf_quiet    --mf-start --noiseless"
  "4800   d_mem150      --mem-time 150"
  "4800   d_mem300      --mem-time 300"
  "4800   d_ay          --probe cavity_y"
  "4800   d_eps01       --eps 0.1"
  "4800   d_a04         --alpha 0.4"
  "19200  d_mf_tp19200  --mf-start"
)
read -r TP STEM EXTRA <<<"${CFG[$((i / 4))]}"
NAME="${STEM}_s${S}"
[[ -f "data/${NAME}.npz" ]] && { echo "have data/${NAME}.npz"; exit 0; }

MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BATCH=$(python -c "
ceil = 4.38e6 * $MEM_MB / 12227 * 0.8
print(max(8, min(1000, int(ceil / (($TP + 500) / 0.2) / 2.0))))")
echo "GPU ${MEM_MB} MiB -> TP=$TP extra='$EXTRA' seed=$S batch=$BATCH -> $NAME"

python run.py --where spin --probe cavity --phase superradiant --only equilibrium \
    --temp 0.3 --omega-c 2 --N 128 --eps 0.2 --window 500 --tau-max 400 \
    --w-max 3 --dt 0.01 --mem-time 60 --seed "$S" \
    --n-traj 8000 --batch "$BATCH" --t-p "$TP" --out "data/${NAME}.npz" $EXTRA
