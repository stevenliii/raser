#!/bin/bash
# Exp. 4: build the code index (entities, call-graph neighbours, Gemma token-embedding vectors)
# for the 112 evaluation tasks and the valid SWE-Gym training tasks. CPU only. Resubmit to resume.
#   sbatch slurm/build_fusion_index.sbatch
# Needs models/gemma-4-12b-it-qat-w4a16-ct, data/snapshots, and data/swegym from
# slurm/prepare_swegym.sbatch with tasks/swegym_valid.json from slurm/validate_swegym.sbatch.
#SBATCH --job-name=raser-fusion-index
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
python scripts/build_code_index.py --data-dir data --task-list tasks/valid_tasks.json --workers 8 "$@"
if [[ -f tasks/swegym_valid.json ]]; then
  python scripts/build_code_index.py --data-dir data/swegym --task-list tasks/swegym_valid.json --workers 8 "$@"
else
  echo "tasks/swegym_valid.json not found: indexed the evaluation tasks only" >&2
fi
