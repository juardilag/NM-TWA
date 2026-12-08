# Sourced by the ccr_rep_*.sbatch jobs: one data directory per job and a header with
# everything that could explain a timing (node, CPU, GPU state, jax).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs "${REP_DIR:-data_rep}"
source ~/envs/fdr/bin/activate
HOST=$(hostname -s)
export BENCH_DATA="$PWD/${REP_DIR:-data_rep}/${KIND}_${HOST}_${SLURM_JOB_ID}"
mkdir -p "$BENCH_DATA"
echo "kind $KIND node $HOST job $SLURM_JOB_ID start $(date -Is)"
lscpu | grep -E "Model name|Socket|Core|^CPU\(s\)"
python - <<'PY'
import jax; print("jax", jax.__version__, jax.devices())
PY
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader
