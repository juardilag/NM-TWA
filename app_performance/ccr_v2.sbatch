#!/bin/bash
# Fig. 8 (fig:cost) and the Performance appendix: the NM-TWA arms, double precision
# throughout (run.py: mem_float32=False). The exact arms of panel (b) do not use keldax
# and come from ccr_rep2_h100.sbatch, ccr_ext_h100.sbatch, ccr_exact_cpu.sbatch and
# ccr_exact_gpu.sbatch. PART selects one workload:
#   ladder  (a) throughput against trajectories, one H100
#   twa     (b) collective and separate spins, 1e5 trajectories
#   ext     (b) separate spins 2048..8192, batches of 2.5e4
#   ext3    (b) separate spins 4096, 8192 as 10 calls of 1e4
#   window  (c) throughput against tau_mem
#   runlen, n1e5, cpu1, cpu20, cpu20p: the numbers of the appendix text
# Data in data_<campaign>_v2/; submit with _submit_v2.sh and _submit_v2_text.sh, from
# this folder, with keldax importable (pip install or PYTHONPATH).
#SBATCH --account=jamirmar
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/v2_%x_%j.out
case $PART in
  ladder) REP_DIR=data_rep2_v2 ;;
  window) REP_DIR=data_window_v2 ;;
  *)      REP_DIR=data_n1e5_v2 ;;
esac
source ./ccr_rep_common.sh
python -c "import keldax; print('keldax from', keldax.__file__)"
case $PART in
  ladder)
    for n in 1000 2000 5000 10000 20000 50000 100000 200000 400000; do
      BENCH_NTRAJ=$n python -u bench.py --arm device --tag n$n || echo "n=$n failed"
    done
    for n in 1000000 2000000; do
      BENCH_NTRAJ=$n BENCH_BATCH=100000 python -u bench.py --arm device --tag n${n}_b1e5 || echo "n=$n failed"
    done ;;
  twa)
    BENCH_NTRAJ=100000 BENCH_SIZES_PERSITE=1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192 \
      python -u bench.py --arm twa || echo "twa failed" ;;
  ext)
    BENCH_NTRAJ=100000 BENCH_BATCH=25000 BENCH_PERSITE_ONLY=1 BENCH_SIZES_PERSITE=2048,4096,8192 \
      BENCH_SUFFIX=_ext python -u bench.py --arm twa || echo "persite failed" ;;
  ext3)
    BENCH_NTRAJ=100000 BENCH_BATCH=10000 BENCH_CALLS=10 BENCH_PERSITE_ONLY=1 BENCH_SIZES_PERSITE=4096,8192 \
      BENCH_SUFFIX=_ext3 python -u bench.py --arm twa || echo "persite failed" ;;
  window)
    BENCH_NTRAJ=100000 BENCH_REPEATS=5 BENCH_NOBATCH=1 BENCH_TAG=$KIND python -u bench.py --arm window ;;
  # Appendix text: run length, the GPU and CPU runs of 1e5 trajectories and 20 pinned
  # single-core CPU processes.
  runlen)
    for T in 20 50 100 200; do
      for M in 12 $T; do
        R=3; [ "$M" -ge 100 ] && R=2
        BENCH_NTRAJ=100000 BENCH_BATCH=25000 BENCH_TMAX=$T BENCH_MEMTIME=$M BENCH_REPEATS=$R \
          python -u bench.py --arm device --tag T${T}_M${M} || echo "T=$T M=$M failed"
      done
    done ;;
  n1e5)
    BENCH_NTRAJ=100000 BENCH_REPEATS=5 python -u bench.py --arm device --tag n1e5 ;;
  cpu1)
    env JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      XLA_FLAGS="--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=1" \
      BENCH_NTRAJ=100000 BENCH_REPEATS=2 taskset -c 0 python -u bench.py --arm device --tag cpu_1core_n1e5 ;;
  cpu20)
    CORES=$(lscpu -p=CPU,SOCKET | grep -v "^#" | awk -F, "\$2==0{print \$1}" | paste -sd,)
    env JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=1" \
      BENCH_NTRAJ=100000 BENCH_REPEATS=2 taskset -c "$CORES" python -u bench.py --arm device --tag cpu_socket_n1e5 ;;
  cpu20p)
    CORES=($(lscpu -p=CPU,SOCKET | grep -v "^#" | awk -F, '$2==0{print $1}'))
    for r in $(seq 0 19); do
      env JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
          XLA_FLAGS="--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=1" \
          SCALE_MODE=strong SCALE_G=20 SCALE_RANK=$r SCALE_TAG=cpu20p BENCH_NTRAJ=100000 BENCH_REPEATS=2 \
          taskset -c ${CORES[$r]} python -u bench.py --arm scaling > "$BENCH_DATA/rank$r.log" 2>&1 &
    done
    wait
    cat "$BENCH_DATA"/rank*.log | grep "strong G=20" ;;
esac
echo "=== v2 $PART $KIND done $(date -Is) ==="
