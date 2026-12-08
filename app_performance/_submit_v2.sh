#!/bin/bash
# Fig. 8 (ccr_v2.sbatch): five independent runs of every part, on the H100 80GB HBM3 of
# the 8-GPU nodes (selected by their CPU), the A100 and the L40S. Run on the cluster
# from the app_performance directory, with keldax importable.
cd "$(dirname "$0")"
GC="--partition=general-compute --qos=general-compute"
SC="--partition=scavenger --qos=scavenger --requeue"
H100="$SC --gres=gpu:nvidia_h100:1 --constraint=CPU-Platinum-8468"
for i in $(seq 5); do
  for part in ladder twa ext ext3; do
    kind=h100; [ $part = twa ] && kind=h100s; [ $part = ext ] && kind=h100x; [ $part = ext3 ] && kind=h100z
    sbatch --parsable --job-name=v2_$part $H100 --export=ALL,PART=$part,KIND=$kind ccr_v2.sbatch
  done
  sbatch --parsable --job-name=v2_win_h100 $H100 --export=ALL,PART=window,KIND=h100 ccr_v2.sbatch
  sbatch --parsable --job-name=v2_win_a100 $GC --gres=gpu:a100-pcie-40gb:1 --export=ALL,PART=window,KIND=a100 ccr_v2.sbatch
  sbatch --parsable --job-name=v2_win_l40s $SC --gres=gpu:nvidia_L40S:1 --export=ALL,PART=window,KIND=l40s ccr_v2.sbatch
done
