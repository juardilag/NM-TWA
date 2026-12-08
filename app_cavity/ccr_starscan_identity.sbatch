#!/bin/bash
# Coupling scan of App. B: thirteen couplings g = 0.2 to 3.0 omega_0 for the one-atom
# Rabi model (omega_z = 0.4, kappa = 1), i.e. 0.22 to 3.35 g_c with
# g_c = sqrt(omega_z (omega_0^2 + kappa^2) / omega_0) = 0.89 omega_0.
# Each coupling: five keldax runs (with and without the spin-1/2 identity) (GPU) and a qutip reference converged in the
# photon cutoff (CPU). Writes star_scan_identity.json.
# Cluster-specific: the account/partition lines and ~/envs/fdr are ours; adapt them.
#SBATCH --job-name=idtscan
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=logs/starscan_identity.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:${KELDAX_SRC:-$HOME/nmtwa_idt/src} XLA_PYTHON_CLIENT_PREALLOCATE=false
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == 'gpu'"
python -u star_scan.py --part engines --out star_scan_identity.json \
    --couplings 0.2,0.4,0.6,0.8,1.0,1.2,1.4,1.6,1.8,2.0,2.4,2.8,3.0
echo "=== starscan done ==="
