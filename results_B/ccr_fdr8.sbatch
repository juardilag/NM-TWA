#!/bin/bash
# 2026-12-12: superradiant sigma^x cell of Fig. 4 (N = 512, g = 1.2) with the longest lag of the other cells.
# Same code, seeds, start and trajectory counts as f6_sx (ccr_fdr6.sbatch), with tau_max = 400 instead of 80
# (the regulator follows: eta = 2.5/400):
#   f8_sx_tau400   sigma^x, tau_max = 400      8 x 4000
# Question: linewidths of the two polaritons in chi''; at tau_max = 80 the window alone gives FWHM 0.084.
#SBATCH --job-name=fdr8
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint="A100|L40S|H100"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --exclude=cpn-d01-35
#SBATCH --array=0-7
#SBATCH --output=logs/fdr8_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:$HOME/keldax_conv030/src
python -c "import jax, keldax; d=jax.devices(); print(d, keldax.__file__); assert d[0].platform=='gpu'"
SED=( 101 202 303 404 505 606 707 808 )
i=$SLURM_ARRAY_TASK_ID
S=${SED[$((i % 8))]}
#  probe  eps  tau  wmax NT    dt    mem  stem
CFG=(
  "sx     0.5  400  8    4000  0.01  60   f8_sx_tau400"
)
read -r PR EPS TAU WMAX NT DT MEM STEM <<<"${CFG[$((i / 8))]}"
N=512; TP=4800
NAME="${STEM}_s${S}"
[[ -f "data/${NAME}.npz" ]] && { echo "have data/${NAME}.npz"; exit 0; }
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
# batch 2.5 times smaller than in fdr6, as in fdr7
BATCH=$(python -c "
ceil = 4.38e6 * $MEM_MB / 12227 * 0.8 / 2.5
print(max(8, min($NT, int(ceil / (($TP + 500) / 0.2) / max(1.0, $N / 64)))))")
echo "GPU ${MEM_MB} MiB -> $PR N=$N g=1.2 dt=$DT mem=$MEM seed=$S batch=$BATCH -> $NAME"
python run.py --where spin --probe $PR --phase superradiant --only equilibrium \
    --temp 0.3 --omega-c 2 --N $N --eps $EPS --window 500 --tau-max $TAU --d-tau 0.2 \
    --w-max $WMAX --dt $DT --mem-time $MEM --seed "$S" --g 1.2 --mf-start \
    --n-traj $NT --batch "$BATCH" --t-p "$TP" --out "data/${NAME}.npz"
