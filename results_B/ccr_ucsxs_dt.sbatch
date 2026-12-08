#!/bin/bash
# Time-step check of the cavity-bath sigma^x cell (t030_ucsxs_*), 2026-11-16: at dt = 0.01
# the superradiant order parameter drifts by an integration error before t_p = 4800, so the
# ratio 0.07 and chi'' < 0 at the upper polariton may be artefacts. Same four seeds at dt = 0.005.
#SBATCH --job-name=ucsxsdt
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
#SBATCH --array=0-3
#SBATCH --exclude=cpn-d01-35
#SBATCH --output=logs/ucsxsdt_%a.out
set -euo pipefail
cd "$HOME/keldax_rev/NM-TWA-paper/results_B"
mkdir -p logs data
export PYTHONPATH=$HOME/keldax_rev/src:.:..
source $HOME/envs/fdr/bin/activate
python -c "import jax; assert jax.devices()[0].platform == 'gpu', jax.devices()"
SED=( 101 202 303 404 )
S=${SED[$SLURM_ARRAY_TASK_ID]}
N=128; NT=8000; TP=4800
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BATCH=$(python -c "
ceil = 4.38e6 * $MEM_MB / 12227 * 0.8
print(max(8, min(1000, int(ceil / (($TP + 500) / 0.2) / max(1.0, $N / 64)))))")
python run.py --where cavity_sx --probe sx --phase superradiant --only equilibrium --N "$N" \
    --temp 0.30 --omega-c 1 --eps 0.5 --t-p "$TP" --window 500 --tau-max 80 --w-max 8 \
    --seed "$S" --dt 0.005 --n-traj "$NT" --batch "$BATCH" --out "data/t030_ucsxs_tp4800_dt0005_s${S}.npz"
