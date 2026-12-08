#!/bin/bash
# Fig. 8(b) exact arm on the CPU up to ~1e3 s (2026-10-29): QuTiP Lindblad at one size N
# per job (N = 40, 48, 56, 64; sbatch --export=ALL,N=<N>), five jobs per size, so that a
# preemption costs one point only. Same host as the other exact runs: the Xeon Platinum
# 8468 of an H100 node, 8 threads. Data in data_n1e5/exactcpu_<node>_<job>/bench_exact_cpuN<N>.npz.
#SBATCH --job-name=n5_excpu
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:nvidia_h100:1
#SBATCH --constraint=CPU-Platinum-8468
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=logs/n5_excpu_%j.out
KIND=exactcpu; REP_DIR=data_n1e5; source ./ccr_rep_common.sh
OMP_NUM_THREADS=8 BENCH_REPEATS=3 BENCH_SIZES_EXACT=$N BENCH_SUFFIX=_cpuN$N \
  python -u bench.py --arm exact || echo "exact cpu failed"
echo "=== n5 exact cpu N=$N done $(date -Is) ==="
