#!/bin/bash
# Short GPU smoke test for slurm/train_sft.sbatch: train a few micro-steps (longest example first,
# one optimizer step), save the adapter, then run the vLLM serving check on one task. Uses a copy
# of the agent so it can't touch agents/raw_state_sft/adapters. Needs the data from a render check:
#   sbatch slurm/smoke_train.sbatch            (data: results/sft_check2/raw_state.jsonl)
#SBATCH --job-name=raser-smoke
#SBATCH --partition=ice-gpu,coc-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=HX00|A100-80GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=results/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/scratch/.cache/uv}"
source .venv/bin/activate
source scripts/podman_env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c 'import peft' 2>/dev/null || uv pip install -q --no-deps peft

SMOKE=results/smoke_train
rm -rf "$SMOKE"; mkdir -p "$SMOKE/agent"
cp -r agents/raw_state_sft/{agent.yaml,configs,eval_config.yaml,prompts} "$SMOKE/agent/"
python scripts/train_sft.py --data "${DATA:-results/sft_check2/raw_state.jsonl}" --model models/gemma-4-12b-it \
  --out "$SMOKE/agent/adapters/raw_sft" --log-dir "$SMOKE/log" \
  --max-micro-steps 4 --check-steps 4 --grad-accum 2 --held-out 0.02
nvidia-smi --query-gpu=memory.used --format=csv

python scripts/run_eval.py --run-name smoke_train_check --agent "$SMOKE/agent" \
  --model-path models/gemma-4-12b-it-qat-w4a16-ct --data-dir data/swegym --task-envs envs_swegym \
  --task-list tasks/swegym_valid.json --limit 1 --port 8160
python - <<'EOF'
import glob, json, sys
rows = [json.loads(l) for f in glob.glob('results/smoke_train_check/part-*/task_results.jsonl') for l in open(f)]
if not rows or rows[-1].get('error') and not str(rows[-1]['error']).startswith('Agent exceeded') \
        or not rows[-1].get('tool_calls'):
    sys.exit(f'Adapter serving check failed: {rows[-1] if rows else "no result"}')
print('SMOKE PASSED:', {k: rows[-1].get(k) for k in ('instance_id', 'tool_calls', 'resolved')})
EOF
