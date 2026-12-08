#!/bin/bash
# Time-step check of the superradiant cavity-bath cell of Fig. 4 (t030_ucavs_*).
# Its order parameter drifts by an integration error that halving dt slows about
# fourfold (relaxation.py --noiseless --dt), and the cell is measured at t_p = 4800
# during that drift. Rerun the four seeds at dt = 0.005 and compare the ratio.
#SBATCH --job-name=ucavsdt
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=36:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/ucavsdt_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:$HOME/twax_f3dt
SED=( 101 202 303 404 )
S=${SED[$SLURM_ARRAY_TASK_ID]}
N=128; NT=8000; TP=4800
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BATCH=$(python -c "
ceil = 4.38e6 * $MEM_MB / 12227 * 0.8
print(max(8, min(1000, int(ceil / (($TP + 500) / 0.2) / max(1.0, $N / 64)))))")
python run.py --where cavity --phase superradiant --only equilibrium --N "$N" --temp 0.30 \
    --t-p "$TP" --window 500 --tau-max 400 --w-max 3 --seed "$S" --dt 0.005 \
    --n-traj "$NT" --batch "$BATCH" --out "data/t030_ucavs_dt0005_s${S}.npz"
