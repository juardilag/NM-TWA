#!/bin/bash
# 2026-12-11: time-step convergence of Fig. 6(b) at strong coupling (kappa = omega_0, omega_z = 0.4 omega_0).
# At dt = 0.01 the uncorrected deviation is not converged above about g = 4 omega_0 (it falls from 0.137
# to 0.014 at g = 5 when dt goes to 0.0025). One task per (g, dt), each writing its own json:
#   g = 3.2, 3.4, 3.6, 3.8, 4.0, 4.2, 4.5, 5.0 omega_0;  dt = 0.0025, 0.00125.
# The library is twax (checkout put on PYTHONPATH by TWAX_SRC). Cluster-specific lines as in ccr_starscan_identity.sbatch.
#SBATCH --job-name=starscandt
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint="A100|L40S|H100"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --array=0-15
#SBATCH --output=logs/starscandt_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data/star_general
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:${TWAX_SRC:-$HOME/twax_lib/src} XLA_PYTHON_CLIENT_PREALLOCATE=false SCAN_BATCH=4000
python -c "import jax, twax; d = jax.devices(); print(d, twax.__file__); assert d[0].platform == 'gpu'"
GS=(3.2 3.4 3.6 3.8 4.0 4.2 4.5 5.0)
DTS=(0.0025 0.00125)
i=$SLURM_ARRAY_TASK_ID
G=${GS[$((i % 8))]}; DT=${DTS[$((i / 8))]}
OUT=data/star_general/star_scan_dt${DT}_g${G}_k1.0_w0.4.json
[[ -f "$OUT" ]] && { echo "have $OUT"; exit 0; }
python -u star_scan.py --part engines --kappa 1.0 --omega-z 0.4 --dt $DT \
    --ncuts 12,16,24,36,48,64 --out "$OUT" --couplings $G
