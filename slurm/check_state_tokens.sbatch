#!/bin/bash
# Check the ontology state's token estimate with Gemma's real tokenizer. CPU only.
#   sbatch slurm/check_state_tokens.sbatch                  # uses results/baseline_12b_seed1
#   sbatch slurm/check_state_tokens.sbatch results/<run>
#SBATCH --job-name=raser-state-tokens
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
python scripts/check_state_tokens.py "${1:-results/baseline_12b_seed1}"
