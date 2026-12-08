#!/bin/bash
# Exact arm of Fig. 8(b) up to N = 24 on the host CPU of one H100 80GB HBM3 node
# (2026-10-13), ten jobs (submit this script ten times); data go to data_rep2/. Only the
# exact arm (last command, bench_exact.npz) is used: the NM-TWA timings of this campaign
# were superseded by ccr_v2.sbatch, and their output is not shipped.
#SBATCH --account=jamirmar
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:nvidia_h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:30:00
#SBATCH --output=logs/rep2_h100_%j.out
KIND=h100; REP_DIR=data_rep2; source ./ccr_rep_common.sh
BENCH_NTRAJ=10000 BENCH_REPEATS=5 BENCH_TAG=base python -u bench.py --arm device || echo "base failed"
for n in 1000 2000 5000 10000 20000 50000 100000 200000 400000; do
  BENCH_NTRAJ=$n python -u bench.py --arm device --tag n$n || echo "n=$n failed"
done
for n in 1000000 2000000; do
  BENCH_NTRAJ=$n BENCH_BATCH=100000 python -u bench.py --arm device --tag n${n}_b1e5 || echo "n=$n failed"
done
BENCH_NTRAJ=100000 BENCH_NOBATCH=1 BENCH_WINDOWS=0.01,12,20 BENCH_TAG=sat python -u bench.py --arm window || echo "window failed"
for T in 20 50 100 200; do
  for M in 12 $T; do
    R=3; [ "$M" -ge 100 ] && R=2
    BENCH_NTRAJ=10000 BENCH_TMAX=$T BENCH_MEMTIME=$M BENCH_REPEATS=$R python -u bench.py --arm device --tag T${T}_M${M} || echo "T=$T M=$M failed"
  done
done
BENCH_NTRAJ=10000 python -u bench.py --arm twa
OMP_NUM_THREADS=8 python -u bench.py --arm exact
echo "=== rep2 h100 done $(date -Is) ==="
