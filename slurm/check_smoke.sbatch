#!/bin/bash
# Check a smoke run; fails (so afterok jobs never start) if anything is wrong. CPU only.
#   sbatch --dependency=afterany:<smoke job> slurm/check_smoke.sbatch results/ontology_v2_smoke 2
#SBATCH --job-name=raser-check-smoke
#SBATCH --partition=ice-cpu,coc-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=results/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
python scripts/check_smoke.py "$1" --tasks "$2"
