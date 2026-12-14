#!/bin/bash
# Fig. 4 (N = 512) with the rotation step of twax 71a7cca; cells, seeds and settings of ccr_fdr6 (f6_*, drawn),
# of the superradiant sigma^x cell with tau_max = 400 (f8_*) and of the checks of ccr_fdr7 (f7_*).
#SBATCH --job-name=rotf4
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
#SBATCH --constraint="A100|L40S|H100"
#SBATCH --array=0-71
#SBATCH --output=logs/rotf4_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:${TWAX_SRC:-$HOME/twax_71a7cca/src} XLA_PYTHON_CLIENT_PREALLOCATE=false
python -c "import jax, twax; d=jax.devices(); print(d, twax.__file__); assert d[0].platform==\"gpu\""
i=$SLURM_ARRAY_TASK_ID
SED=( 101 202 303 404 505 606 707 808 )
S=${SED[$((i % 8))]}
#  phase         probe  eps  TP   tau  wmax NT   dt    mem shrink stem               extra
CFG=(
  "normal        cavity 0.2  1200 400  3    1000 0.01  60  1   f6_ax_n_N512      "
  "normal        sx     0.5  1200 400  3    4000 0.01  60  1   f6_sx_n_N512      "
  "superradiant  cavity 0.2  4800 400  3    2000 0.01  60  1   f6_ax_s_g1.2_N512 --g 1.2 --mf-start"
  "superradiant  sx     0.5  4800 80   8    4000 0.01  60  1   f6_sx_s_g1.2_N512 --g 1.2 --mf-start"
  "superradiant  sx     0.5  4800 400  8    4000 0.01  60  2.5 f8_sx_tau400      --g 1.2 --mf-start"
  "superradiant  cavity 0.2  4800 400  3    2000 0.005 60  2.5 f7_ax_dt0005      --g 1.2 --mf-start"
  "superradiant  cavity 0.2  4800 400  3    2000 0.01  150 2.5 f7_ax_mem150      --g 1.2 --mf-start"
  "superradiant  sx     0.5  4800 80   8    4000 0.005 60  2.5 f7_sx_dt0005      --g 1.2 --mf-start"
  "superradiant  sx     0.5  4800 80   8    4000 0.01  150 2.5 f7_sx_mem150      --g 1.2 --mf-start"
)
read -r PH PR EPS TP TAU WMAX NT DT MEM SHR STEM EXTRA <<<"${CFG[$((i / 8))]}"
N=512; NAME="${STEM}_s${S}"
[[ -f "data/${NAME}.npz" ]] && { echo "have data/${NAME}.npz"; exit 0; }
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BATCH=$(python -c "
ceil = 4.38e6 * $MEM_MB / 12227 * 0.8 / $SHR
print(max(8, min($NT, int(ceil / (($TP + 500) / 0.2) / max(1.0, $N / 64)))))")
echo "GPU ${MEM_MB} MiB -> $PH $PR dt=$DT mem=$MEM seed=$S batch=$BATCH extra=$EXTRA -> $NAME"
python run.py --where spin --probe $PR --phase $PH --only equilibrium \
    --temp 0.3 --omega-c 2 --N $N --eps $EPS --window 500 --tau-max $TAU --d-tau 0.2 \
    --w-max $WMAX --dt $DT --mem-time $MEM --seed "$S" \
    --n-traj $NT --batch "$BATCH" --t-p "$TP" --out "data/${NAME}.npz" $EXTRA
echo "=== DONE $i ==="
