#!/bin/bash
# Three tests of the hot lower polariton of III B2 (2026-11-11), same settings as ccr_diag2 (mean-field start):
#   f3_mf_N{256,512,1024}_tp19200   1/N extrapolation at long wait (N=128 at tp19200 = d_mf_tp19200)
#   f3_star_tp{4800,19200}          collective star (--star), N=128
#   f3_lin_tp4800, f3_lin_cl_tp4800 linearised NM-TWA (--linear), quantum and classical noise, N=128
#SBATCH --job-name=fdr3
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --exclude=cpn-d01-35
#SBATCH --array=0-27
#SBATCH --output=logs/fdr3_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:$HOME/keldax_conv030/src
python -c "import jax, keldax; d=jax.devices(); print(d, keldax.__file__); assert d[0].platform=='gpu'"
SED=( 101 202 303 404 )
i=$SLURM_ARRAY_TASK_ID
S=${SED[$((i % 4))]}
CFG=(
  "19200  256  f3_mf_N256_tp19200   --mf-start"
  "19200  512  f3_mf_N512_tp19200   --mf-start"
  "19200  1024 f3_mf_N1024_tp19200  --mf-start"
  "4800   128  f3_star_tp4800       --mf-start --star"
  "19200  128  f3_star_tp19200      --mf-start --star"
  "4800   128  f3_lin_tp4800        --mf-start --linear"
  "4800   128  f3_lin_cl_tp4800     --mf-start --linear --classical"
)
read -r TP N STEM EXTRA <<<"${CFG[$((i / 4))]}"
NAME="${STEM}_s${S}"
[[ -f "data/${NAME}.npz" ]] && { echo "have data/${NAME}.npz"; exit 0; }
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BATCH=$(python -c "
ceil = 4.38e6 * $MEM_MB / 12227 * 0.8
print(max(8, min(1000, int(ceil / (($TP + 500) / 0.2) / max(1.0, $N / 64)))))")
echo "GPU ${MEM_MB} MiB -> TP=$TP N=$N extra='$EXTRA' seed=$S batch=$BATCH -> $NAME"
python run.py --where spin --probe cavity --phase superradiant --only equilibrium \
    --temp 0.3 --omega-c 2 --N $N --eps 0.2 --window 500 --tau-max 400 \
    --w-max 3 --dt 0.01 --mem-time 60 --seed "$S" \
    --n-traj 8000 --batch "$BATCH" --t-p "$TP" --out "data/${NAME}.npz" $EXTRA
