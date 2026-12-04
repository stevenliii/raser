#!/bin/bash
# Exp. 2 stage C in one job: build SFT data from the collection runs, train the LoRA (with a
# finite-loss check before the full run), then serve the adapter with vLLM on one SWE-Gym task
# to confirm it loads on the 4-bit QAT checkpoint. Needs models/gemma-4-12b-it
# (slurm/download_model.sbatch --framework transformers --name gemma-4-12b-it).
#SBATCH --job-name=raser-train
#SBATCH --partition=ice-gpu,coc-gpu  # coc-gpu has A100 80 GB and a shorter queue
#SBATCH --gres=gpu:1
#SBATCH --constraint=HX00|A100-80GB  # bf16 12B + LoRA at 32k tokens needs 80 GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=results/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/scratch/.cache/uv}"
source .venv/bin/activate
source scripts/podman_env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# peft without dependencies, so vLLM's pinned torch and transformers stay as they are.
python -c 'import peft' 2>/dev/null || uv pip install -q --no-deps peft

# No length cap here: train_sft.py splits runs longer than --max-tokens into windows.
python scripts/build_sft_data.py results/collect_raw_seed* --out data/sft/raw_state.jsonl --max-chars 100000000
python scripts/train_sft.py --data data/sft/raw_state.jsonl --model models/gemma-4-12b-it \
  --out agents/raw_state_sft/adapters/raw_sft --log-dir results/train_raw_sft --time-limit-minutes 400 "$@"

# Serving check: the adapter must load in vLLM and drive the agent through one task.
python scripts/run_eval.py --run-name train_raw_sft_check --agent agents/raw_state_sft \
  --model-path models/gemma-4-12b-it-qat-w4a16-ct --data-dir data/swegym --task-envs envs_swegym \
  --task-list tasks/swegym_valid.json --limit 1 --port 8150
python - <<'EOF'
import glob, json, sys
rows = [json.loads(l) for f in glob.glob('results/train_raw_sft_check/part-*/task_results.jsonl') for l in open(f)]
if not rows or rows[-1].get('error') and not str(rows[-1]['error']).startswith('Agent exceeded') \
        or not rows[-1].get('tool_calls'):
    sys.exit(f'Adapter serving check failed: {rows[-1] if rows else "no result"}')
print('Adapter serving check passed:', {k: rows[-1].get(k) for k in ('instance_id', 'tool_calls', 'resolved')})
EOF
