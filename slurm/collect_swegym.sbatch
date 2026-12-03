#!/bin/bash
# Exp. 2 stage B: run the raw-state agent on the valid SWE-Gym training tasks. Each sample (seed)
# is split into two halves of the task list so every job fits in PACE's 8-hour limit:
# array index 1 = seed 1 half a, 2 = seed 1 half b, 3 = seed 2 half a, 4 = seed 2 half b.
# Needs tasks/swegym_valid.json from slurm/validate_swegym.sbatch. Resubmit an index to resume it.
#   sbatch --array=1-4%2 slurm/collect_swegym.sbatch
# Then: python scripts/build_sft_data.py results/collect_raw_seed* --out data/sft/raw_state.jsonl
# Collection isn't a compared run, so it takes any H100, H200, A100 (80 or 40 GB) or L40S.
#SBATCH --job-name=raser-collect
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
INDEX="${SLURM_ARRAY_TASK_ID:-1}"
SEED=$(( (INDEX + 1) / 2 ))
HALF=$([ $((INDEX % 2)) -eq 1 ] && echo a || echo b)
LIST="tasks/swegym_valid_${HALF}.json"
# Alternate tasks between the halves, so both get a mix of repos.
python - "$HALF" <<'EOF'
import json, os, sys
half = sys.argv[1]
ids = json.load(open('tasks/swegym_valid.json'))
# Write then rename, so jobs starting together never read a half-written list.
tmp = f'tasks/swegym_valid_{half}.json.{os.getpid()}'
json.dump(ids[0 if half == 'a' else 1::2], open(tmp, 'w'), indent=1)
os.replace(tmp, f'tasks/swegym_valid_{half}.json')
EOF
echo "seed $SEED half $HALF: $(python -c "import json;print(len(json.load(open('$LIST'))))") tasks"
python scripts/run_eval.py \
  --run-name "collect_raw_seed${SEED}${HALF}" \
  --agent agents/collect_raw \
  --seed "$SEED" \
  --model-path models/gemma-4-12b-it-qat-w4a16-ct \
  --data-dir data/swegym \
  --task-envs envs_swegym \
  --task-list "$LIST" \
  --concurrency "${CONCURRENCY:-4}" \
  --port $((8100 + INDEX)) \
  "$@"
