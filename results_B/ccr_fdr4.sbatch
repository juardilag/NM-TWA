#!/bin/bash
# Hossein's note on Fig. 4b (2026-12-09): is the hot a_x lower polariton zero-point
# leakage (excess shrinks with N, linear dynamics exact) or slow thermalization?
# Every config: 8 seeds x 500 trajectories (cost grows as t_w^2, so tasks are split).
#   f4_{px,mf}_N{64,256,512}_tp38400   N scan, both starts (N=128: t030_uspcs_tp38400, d2_mf_tp38400)
#   f4_lin{,_cl}_tp{19200,38400}       linearized NM-TWA, quantum / classical noise, mean-field start
#   f4_mf_g{1.2,1.5}_tp{19200,38400}   g above g_c (0.82), mean-field start (+x start splits the wells there)
#SBATCH --job-name=fdr4
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --exclude=cpn-d01-35
#SBATCH --array=0-111
#SBATCH --output=logs/fdr4_%a.out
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
  "38400  64   2.0  f4_px_N64_tp38400       "
  "38400  64   2.0  f4_mf_N64_tp38400       --mf-start"
  "38400  256  2.0  f4_px_N256_tp38400      "
  "38400  256  2.0  f4_mf_N256_tp38400      --mf-start"
  "38400  512  2.0  f4_px_N512_tp38400      "
  "38400  512  2.0  f4_mf_N512_tp38400      --mf-start"
  "19200  128  2.0  f4_lin_tp19200          --mf-start --linear"
  "38400  128  2.0  f4_lin_tp38400          --mf-start --linear"
  "19200  128  2.0  f4_lin_cl_tp19200       --mf-start --linear --classical"
  "38400  128  2.0  f4_lin_cl_tp38400       --mf-start --linear --classical"
  "19200  128  1.2  f4_mf_g1.2_tp19200      --mf-start"
  "38400  128  1.2  f4_mf_g1.2_tp38400      --mf-start"
  "19200  128  1.5  f4_mf_g1.5_tp19200      --mf-start"
  "38400  128  1.5  f4_mf_g1.5_tp38400      --mf-start"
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
