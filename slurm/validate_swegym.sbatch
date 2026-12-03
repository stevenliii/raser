#!/bin/bash
# Exp. 2 training tasks: grade reference and empty patches for the SWE-Gym subset, then
# write the valid list to tasks/swegym_valid.json. No GPU needed. Resubmit to resume.
# Needs slurm/prepare_swegym.sbatch first.
#SBATCH --job-name=raser-swegym-validate
#SBATCH --partition=ice-cpu,coc-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=results/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
source scripts/podman_env.sh
# Only tasks whose packages built.
python - <<'EOF'
import json
manifest = json.load(open('envs_swegym/manifest.json'))
built = sorted(k for k, v in manifest.items() if v['status'] != 'failed')
json.dump(built, open('envs_swegym/built.json', 'w'), indent=1)
print(f'{len(built)} of {len(manifest)} SWE-Gym environments built')
EOF
for mode in reference empty; do
  python scripts/run_eval.py --run-name "swegym_validate_$mode" --mode "$mode" \
    --data-dir data/swegym --task-envs envs_swegym --task-list envs_swegym/built.json --concurrency 6
done
python scripts/validation_report.py --reference-run swegym_validate_reference \
  --empty-run swegym_validate_empty --envs-dir envs_swegym --write-valid tasks/swegym_valid.json
