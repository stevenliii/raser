#!/bin/bash
# Exp. 2 stage B: run the raw-state agent on the valid SWE-Gym training tasks, one job per
# sample. Needs tasks/swegym_valid.json from slurm/validate_swegym.sbatch. Resubmit to resume.
#   sbatch --array=1-4 slurm/collect_swegym.sbatch
# Then: python scripts/build_sft_data.py results/collect_raw_seed* --out data/sft/raw_state.jsonl
#SBATCH --job-name=raser-collect
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=HX00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=results/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
source scripts/podman_env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
SEED="${SLURM_ARRAY_TASK_ID:-1}"
python scripts/run_eval.py \
  --run-name "collect_raw_seed${SEED}" \
  --agent agents/collect_raw \
  --seed "$SEED" \
  --model-path models/gemma-4-12b-it-qat-w4a16-ct \
  --data-dir data/swegym \
  --task-envs envs_swegym \
  --task-list tasks/swegym_valid.json \
  --concurrency "${CONCURRENCY:-4}" \
  --port $((8100 + SEED)) \
  "$@"
