#!/bin/bash
# Extension of the exact arm of Fig. 8(b) to N = 28, 32 (2026-10-15), same H100 class and
# settings as ccr_rep2_h100.sbatch, ten jobs. Its per-site NM-TWA arm (1e4 trajectories,
# library then named twax, in $HOME/twax_run) is superseded by ccr_v2.sbatch.
# Writes bench_persite_gpu_ext.npz and bench_exact_ext.npz into data_rep2/ext_<node>_<job>/.
#SBATCH --job-name=ext_h100
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:nvidia_h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=logs/ext_h100_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/envs/fdr/bin/activate
export PYTHONPATH=.:..:$HOME/twax_run
export BENCH_DATA=data_rep2/ext_$(hostname -s)_${SLURM_JOB_ID}
mkdir -p "$BENCH_DATA" logs
nvidia-smi --query-gpu=name --format=csv,noheader
BENCH_NTRAJ=10000 BENCH_PERSITE_ONLY=1 BENCH_SIZES_PERSITE=1024,2048,4096,8192 BENCH_SUFFIX=_ext \
  python -u bench.py --arm twa || echo "persite failed"
OMP_NUM_THREADS=8 BENCH_SIZES_EXACT=24,28,32 BENCH_SUFFIX=_ext python -u bench.py --arm exact || echo "exact failed"
echo "=== ext done $(date -Is) ==="
