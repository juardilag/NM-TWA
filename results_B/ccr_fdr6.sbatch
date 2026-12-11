#!/bin/bash
# 2026-12-10: whole Fig. 4 at N=512 with the superradiant cells at g=1.2 (mean-field start),
# to compare with the production figure (N=128, g=2). Normal phase stays at g=0.4.
# Settings copied from the production cells (t030_uspcn/uspnn, t030_uspcs_tp4800, tsw_T030_tp4800);
# only N, g, start and trajectory counts differ. sigma^x gets 4x the trajectories: its pulse
# response is ~1/N while its noise is ~1/sqrt(N).
#   f6_ax_n_N512      a_x, normal, t_p 1200          8 x 1000
#   f6_sx_n_N512      sigma^x, normal, t_p 1200      8 x 4000
#   f6_ax_s_g1.2_N512 a_x, g=1.2, mf start, t_p 4800 8 x 2000
#   f6_sx_s_g1.2_N512 sigma^x, g=1.2, mf start, 4800 8 x 4000
#SBATCH --job-name=fdr6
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
#SBATCH --array=0-31
#SBATCH --output=logs/fdr6_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:$HOME/keldax_conv030/src
python -c "import jax, keldax; d=jax.devices(); print(d, keldax.__file__); assert d[0].platform==\"gpu\""
SED=( 101 202 303 404 505 606 707 808 )
i=$SLURM_ARRAY_TASK_ID
S=${SED[$((i % 8))]}
#     phase         probe  eps  TP    tau  wmax NT    stem                extra
CFG=(
  "normal         cavity 0.2  1200  400  3    1000  f6_ax_n_N512        "
  "normal         sx     0.5  1200  400  3    4000  f6_sx_n_N512        "
  "superradiant   cavity 0.2  4800  400  3    2000  f6_ax_s_g1.2_N512   --g 1.2 --mf-start"
  "superradiant   sx     0.5  4800  80   8    4000  f6_sx_s_g1.2_N512   --g 1.2 --mf-start"
)
read -r PH PR EPS TP TAU WMAX NT STEM EXTRA <<<"${CFG[$((i / 8))]}"
N=512
NAME="${STEM}_s${S}"
[[ -f "data/${NAME}.npz" ]] && { echo "have data/${NAME}.npz"; exit 0; }
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BATCH=$(python -c "
ceil = 4.38e6 * $MEM_MB / 12227 * 0.8
print(max(8, min($NT, int(ceil / (($TP + 500) / 0.2) / max(1.0, $N / 64)))))")
echo "GPU ${MEM_MB} MiB -> $PH $PR TP=$TP N=$N extra=\"$EXTRA\" seed=$S batch=$BATCH -> $NAME"
python run.py --where spin --probe $PR --phase $PH --only equilibrium \
    --temp 0.3 --omega-c 2 --N $N --eps $EPS --window 500 --tau-max $TAU --d-tau 0.2 \
    --w-max $WMAX --dt 0.01 --mem-time 60 --seed "$S" \
    --n-traj $NT --batch "$BATCH" --t-p "$TP" --out "data/${NAME}.npz" $EXTRA
