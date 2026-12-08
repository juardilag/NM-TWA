#!/bin/bash
# Round 2 (2026-11-07): is the hot a_x lower polariton the STATIONARY state of NM-TWA?
# Round 1 (ccr_diag): +x-start runs plateau at A_var ~2.8 by t ~ 2000 (ratio 0.38);
# mean-field start is at 1.72 at t = 5300 and still rising; classical noise cools.
# Decisive control: classical noise must reach Gibbs (ratio w/2T = 1.625) at long wait,
# from either start, while quantum noise stays hot if this is a real NM-TWA effect.
#   d2_cl_tp19200, d2_cl_tp38400   +x start, classical, long waits
#   d2_mf_cl_tp19200               mean-field start, classical, long wait
#   d2_mf_tp38400                  mean-field start, quantum, 8x wait
#   d2_mf_N512                     mean-field start, N = 512: is the N trend the quench?
#SBATCH --job-name=fdrdiag2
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
#SBATCH --array=0-19
#SBATCH --output=logs/diag2_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:$HOME/keldax_conv030/src
python -c "import jax, keldax; d=jax.devices(); print(d, keldax.__file__); assert d[0].platform=='gpu'"

SED=( 101 202 303 404 )
i=$SLURM_ARRAY_TASK_ID
S=${SED[$((i % 4))]}
#     TP     N    stem               extra
CFG=(
  "19200  128  d2_cl_tp19200      --classical"
  "38400  128  d2_cl_tp38400      --classical"
  "19200  128  d2_mf_cl_tp19200   --mf-start --classical"
  "38400  128  d2_mf_tp38400      --mf-start"
  "4800   512  d2_mf_N512         --mf-start"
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
