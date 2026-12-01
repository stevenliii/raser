#!/bin/bash
# Experiment 1: frozen Gemma on the valid tasks. Resubmit to resume.
# Full run, one job per seed:   sbatch --array=1-3 slurm/baseline.sbatch
# Another agent:                AGENT=agents/ontology RUN_PREFIX=ontology_12b_calls50 sbatch --array=1-3 slurm/baseline.sbatch
# One-task test:                RUN_NAME=smoke sbatch -t 00:45:00 slurm/baseline.sbatch --limit 1
# Speed test on 5 tasks:        RUN_NAME=spec_test sbatch -t 01:00:00 slurm/baseline.sbatch --limit 5 --speculative-ngram 4 --port 8011
# Extra arguments go to run_eval.py. The job takes the first free H100, H200, A100 (80 or 40 GB) or L40S; keep the
# same list for every experiment you compare. Runs end at 50 tool calls, so the GPU changes speed, not results.
# Each log starts with the GPU name. Not v100 or rtx_6000: the model needs bfloat16.
# Not mi210 or r9700: they're AMD cards.
#SBATCH --job-name=raser-baseline
#SBATCH --partition=ice-gpu,coc-gpu  # starts in whichever has a GPU first; coc-gpu allows our coc-ice QOS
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

MODEL=gemma-4-12b-it-qat-w4a16-ct
SEED="${SLURM_ARRAY_TASK_ID:-1}"
python scripts/run_eval.py \
  --run-name "${RUN_NAME:-${RUN_PREFIX:-baseline_12b_calls50}_seed${SEED}}" \
  --agent "${AGENT:-agents/gemma_baseline}" \
  --seed "$SEED" \
  --model-path "models/$MODEL" \
  --task-envs envs \
  --task-list tasks/valid_tasks.json \
  --concurrency "${CONCURRENCY:-4}" \
  --port $((8000 + SEED)) \
  "$@"
