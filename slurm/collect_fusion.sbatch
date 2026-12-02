#!/bin/bash
# Exp. 4 GRPO collection: run agents/collect_fusion (frozen Gemma, sampled selections from the
# warm-start encoder) on the GRPO training tasks, one job per group member. Resubmit to resume.
#   python scripts/train_fusion.py grpo-tasks --runs results/collect_raw_seed*   # writes tasks/swegym_grpo.json
#   sbatch --array=1-4 slurm/collect_fusion.sbatch
# Then: sbatch slurm/train_fusion.sbatch grpo
# Exp. 5: AGENT=agents/collect_combined RUN_PREFIX=collect_combined sbatch --array=1-4 slurm/collect_fusion.sbatch
#         then STATE=combined sbatch slurm/train_fusion.sbatch grpo
# Same GPU list, CPUs, memory and concurrency as the evaluation jobs (slurm/baseline.sbatch).
#SBATCH --job-name=raser-collect-fusion
#SBATCH --partition=ice-gpu,coc-gpu  # as slurm/baseline.sbatch
#SBATCH --gres=gpu:1
#SBATCH --constraint=HX00|A100-80GB|A100-40GB|L40S
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=results/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
source scripts/podman_env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
SEED="${SLURM_ARRAY_TASK_ID:-1}"
python scripts/run_eval.py \
  --run-name "${RUN_PREFIX:-collect_fusion}_seed${SEED}" \
  --agent "${AGENT:-agents/collect_fusion}" \
  --seed "$SEED" \
  --model-path models/gemma-4-12b-it-qat-w4a16-ct \
  --data-dir data/swegym \
  --task-envs envs_swegym \
  --task-list "${TASK_LIST:-tasks/swegym_grpo.json}" \
  --concurrency "${CONCURRENCY:-4}" \
  --port $((8200 + SEED)) \
  "$@"
