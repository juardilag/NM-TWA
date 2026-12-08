#!/bin/bash
# General coupling scan of App. B: does the crossover of the star-product correction
# scale with kappa, omega_z or g_c? Five (kappa, omega_z) cases, 15 couplings up to 5 omega_0.
# Writes star_scan_general_k{kappa}_w{omega_z}.json. Cluster-specific lines as in ccr_starscan_identity.sbatch.
#SBATCH --job-name=genscan
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/genscan_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:${KELDAX_SRC:-$HOME/nmtwa_idt/src} XLA_PYTHON_CLIENT_PREALLOCATE=false
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == 'gpu'"
# kappa omega_z dt: dt must resolve omega_max = 200 max(w, kappa), hence 0.005 at kappa = 2
CASES=("1.0 0.4 0.01" "0.5 0.4 0.01" "2.0 0.4 0.005" "1.0 0.2 0.01" "1.0 0.8 0.01")
read K W DT <<< "${CASES[$SLURM_ARRAY_TASK_ID]}"
python -u star_scan.py --part engines --kappa $K --omega-z $W --dt $DT \
    --ncuts 12,16,24,36,48,64,96 \
    --out star_scan_general_k${K}_w${W}.json \
    --couplings 0.2,0.4,0.6,0.8,1.0,1.2,1.4,1.6,1.8,2.0,2.4,2.8,3.2,4.0,5.0
echo "=== genscan $K $W done ==="
