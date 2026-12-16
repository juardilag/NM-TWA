#!/bin/bash
# Support of Sec. III B 2 ("we attribute these deviations mainly to the truncation"), at the settings of the
# superradiant cells of Fig. 4 (g = 1.2, T = 0.3, t_w = 4800, eight seeds), twax 71a7cca:
#   f9_{ax,sx}_lin    equations linearized about the mean-field state (Heun step: a linearized spin does not rotate)
#   f9_ax_N{128,1024} a_x as in Fig. 4 at other N (rotation step); N = 512 is f6_ax_s_g1.2_N512
#SBATCH --job-name=supp
#SBATCH --account=jamirmar
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --exclude=cpn-d01-35
#SBATCH --constraint="A100|L40S|H100"
#SBATCH --array=0-31
#SBATCH --output=logs/supp_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:${TWAX_SRC:-$HOME/twax_71a7cca/src} XLA_PYTHON_CLIENT_PREALLOCATE=false
python -c "import jax, twax; d=jax.devices(); print(d, twax.__file__); assert d[0].platform==\"gpu\""
i=$SLURM_ARRAY_TASK_ID
SED=( 101 202 303 404 505 606 707 808 )
S=${SED[$((i % 8))]}
#  probe  eps  tau  wmax NT   shrink N    stem       extra
CFG=(
  "cavity 0.2  400  3    2000 1      512  f9_ax_lin  --linear"
  "sx     0.5  400  8    4000 2.5    512  f9_sx_lin  --linear"
  "cavity 0.2  400  3    2000 1      128  f9_ax_N128 "
  "cavity 0.2  400  3    2000 1      1024 f9_ax_N1024"
)
PH=superradiant TP=4800 DT=0.01 MEM=60
read -r PR EPS TAU WMAX NT SHR N STEM EXTRA <<<"${CFG[$((i / 8))]}"
NAME="${STEM}_s${S}"
[[ -f "data/${NAME}.npz" ]] && { echo "have data/${NAME}.npz"; exit 0; }
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BATCH=$(python -c "
ceil = 4.38e6 * $MEM_MB / 12227 * 0.8 / $SHR
print(max(8, min($NT, int(ceil / (($TP + 500) / 0.2) / max(1.0, $N / 64)))))")
echo "GPU ${MEM_MB} MiB -> $PH $PR dt=$DT mem=$MEM seed=$S batch=$BATCH extra=$EXTRA -> $NAME"
python run.py --where spin --probe $PR --phase $PH --only equilibrium \
    --temp 0.3 --omega-c 2 --N $N --eps $EPS --window 500 --tau-max $TAU --d-tau 0.2 \
    --w-max $WMAX --dt $DT --mem-time $MEM --seed "$S" \
    --n-traj $NT --batch "$BATCH" --t-p "$TP" --out "data/${NAME}.npz" --g 1.2 --mf-start $EXTRA
echo "=== DONE $i ==="
