#!/bin/bash
# Appendix text (ccr_v2.sbatch): run length and 1e5-trajectory runs on the H100, A100
# and L40S, CPU runs on the Xeon Gold 6230 nodes.
# Run on the cluster from app_performance, with keldax importable.
cd "$(dirname "$0")"
GC="--partition=general-compute --qos=general-compute"
SC="--partition=scavenger --qos=scavenger --requeue"
H100="$SC --gres=gpu:nvidia_h100:1 --constraint=CPU-Platinum-8468"
CPU="$GC --constraint=CPU-Gold-6230 --exclusive --cpus-per-task=32"
for i in $(seq 5); do
  sbatch --parsable --job-name=v2_runlen $H100 --time=04:00:00 --export=ALL,PART=runlen,KIND=h100s ccr_v2.sbatch
  sbatch --parsable --job-name=v2_n1e5_h100 $H100 --export=ALL,PART=n1e5,KIND=h100 ccr_v2.sbatch
  sbatch --parsable --job-name=v2_n1e5_a100 $GC --gres=gpu:a100-pcie-40gb:1 --export=ALL,PART=n1e5,KIND=a100 ccr_v2.sbatch
  sbatch --parsable --job-name=v2_n1e5_l40s $SC --gres=gpu:nvidia_L40S:1 --export=ALL,PART=n1e5,KIND=l40s ccr_v2.sbatch
  sbatch --parsable --job-name=v2_cpu1 $CPU --time=06:00:00 --export=ALL,PART=cpu1,KIND=cpu ccr_v2.sbatch
  sbatch --parsable --job-name=v2_cpu20p $CPU --time=03:00:00 --export=ALL,PART=cpu20p,KIND=cpu20p ccr_v2.sbatch
done
for i in 1 2; do
  sbatch --parsable --job-name=v2_cpu20 $CPU --time=06:00:00 --export=ALL,PART=cpu20,KIND=cpu20 ccr_v2.sbatch
done
