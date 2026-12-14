#!/bin/bash
# Cost of individual baths (bench_individual.py), one H100; from this folder, twax importable.
#SBATCH --account=jamirmar
#SBATCH --job-name=indbath
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
KIND=h100; REP_DIR=data_individual
source ./ccr_rep_common.sh
python -c "import jax, twax; assert jax.devices()[0].platform == 'gpu'; print('twax from', twax.__file__)"  || exit 1
python -u bench_individual.py
