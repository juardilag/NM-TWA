#!/bin/bash
# Fig. 8(b) exact arm on the GPU: the QuTiP Lindblad run of bench.py --arm exact through
# qutip-jax (sparse jaxdia operators, diffrax solver, fp64) on one H100. qutip-jax and
# diffrax were installed in ~/qjlib, beside the environment ~/envs/fdr of the other jobs.
# N = 144 was run separately with SIZES=144 SFX=_gpuN144 (the largest N whose photon
# cutoff check fits in 80 GB). Data in data_n1e5/exactgpu_<node>_<job>/.
#SBATCH --job-name=n5_exgpu
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:nvidia_h100:1
#SBATCH --constraint=CPU-Platinum-8468
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/n5_exgpu_%j.out
KIND=exactgpu; REP_DIR=data_n1e5; source ./ccr_rep_common.sh
export PYTHONPATH=$HOME/qjlib${PYTHONPATH:+:$PYTHONPATH}
BENCH_EXACT_GPU=1 BENCH_REPEATS=3 BENCH_SIZES_EXACT=${SIZES:-1,2,4,8,16,24,32,48,64,96,128,160,192,256} \
  BENCH_SUFFIX=${SFX:-_gpu} python -u bench.py --arm exact || echo "exact gpu failed"
echo "=== n5 exact gpu done $(date -Is) ==="
