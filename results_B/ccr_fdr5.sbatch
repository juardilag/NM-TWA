#!/bin/bash
# 2026-12-09: lower polariton closer to g_c with larger N. Mean-field estimate: at g=1.2 Gamma_- is
# 50-100x larger than at g=2 (more spin content, larger cos theta), leak only ~20% smaller -> Delta N_-
# ~1/N instead of ~90/N, relaxation ~1e2 so t_w=4800 suffices. Checks: ratio -> tanh, residual ~1/N, hop=0.
#   f5_{px,mf}_g1.2_N{128,512,1024}_tp4800   8 seeds x 500 traj
#SBATCH --job-name=fdr5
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
#SBATCH --array=0-47
#SBATCH --output=logs/fdr5_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:$HOME/keldax_conv030/src
python -c "import jax, keldax; d=jax.devices(); print(d, keldax.__file__); assert d[0].platform=='gpu'"
SED=( 101 202 303 404 505 606 707 808 )
i=$SLURM_ARRAY_TASK_ID
S=${SED[$((i % 8))]}
#     TP     N    g    stem                    extra
CFG=(
  "4800  128  1.2  f5_px_g1.2_N128_tp4800    "
  "4800  128  1.2  f5_mf_g1.2_N128_tp4800    --mf-start"
  "4800  512  1.2  f5_px_g1.2_N512_tp4800    "
  "4800  512  1.2  f5_mf_g1.2_N512_tp4800    --mf-start"
  "4800  1024 1.2  f5_px_g1.2_N1024_tp4800   "
  "4800  1024 1.2  f5_mf_g1.2_N1024_tp4800   --mf-start"
)
read -r TP N G STEM EXTRA <<<"${CFG[$((i / 8))]}"
NAME="${STEM}_s${S}"
[[ -f "data/${NAME}.npz" ]] && { echo "have data/${NAME}.npz"; exit 0; }
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BATCH=$(python -c "
ceil = 4.38e6 * $MEM_MB / 12227 * 0.8
print(max(8, min(500, int(ceil / (($TP + 500) / 0.2) / max(1.0, $N / 64)))))")
echo "GPU ${MEM_MB} MiB -> TP=$TP N=$N g=$G extra='$EXTRA' seed=$S batch=$BATCH -> $NAME"
python run.py --where spin --probe cavity --phase superradiant --only equilibrium \
    --temp 0.3 --omega-c 2 --N $N --g $G --eps 0.2 --window 500 --tau-max 400 \
    --w-max 3 --dt 0.01 --mem-time 60 --seed "$S" \
    --n-traj 500 --batch "$BATCH" --t-p "$TP" --out "data/${NAME}.npz" $EXTRA
