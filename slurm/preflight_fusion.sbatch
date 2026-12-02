#!/bin/bash
# Exp. 4: check everything an evaluation job does except running Gemma (CPU, a few minutes).
#   sbatch slurm/preflight_fusion.sbatch
# Run it before the GPU jobs start; the log must end with "Preflight passed".
#SBATCH --job-name=raser-preflight-fusion
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=results/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
python scripts/preflight_fusion.py "$@"
