#!/bin/bash
# Exp. 2 training tasks: convert a SWE-Gym subset into data/swegym and build each task's
# packages into envs_swegym. Needs internet, but no GPU or Podman. Resubmit to resume.
# Then: sbatch slurm/validate_swegym.sbatch
#SBATCH --job-name=raser-swegym
#SBATCH --partition=ice-cpu,coc-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/scratch/.cache/uv}"
source .venv/bin/activate
python -c 'import pyarrow' 2>/dev/null || uv pip install -q pyarrow
python scripts/prepare_swegym.py --out data/swegym --workers 8 "$@"
python scripts/build_task_envs.py --data-dir data/swegym --out-dir envs_swegym --workers 8
