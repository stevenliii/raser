#!/bin/bash
# Exp. 5: check everything an evaluation job does except running Gemma (CPU, a few minutes).
#   sbatch slurm/preflight_combined.sbatch
# Run it after training the Exp. 5 encoder and before the GPU jobs; the log must end with "Preflight passed".
#SBATCH --job-name=raser-preflight-combined
#SBATCH --partition=ice-cpu,coc-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=results/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
python scripts/preflight_combined.py "$@"
