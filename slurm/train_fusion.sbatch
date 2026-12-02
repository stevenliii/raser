#!/bin/bash
# Exp. 4 and 5: train the fusion encoder on CPU (about 3M parameters; Gemma stays frozen).
#   sbatch slurm/train_fusion.sbatch warmstart     supervised localization warm start; replays
#                                                  Exp. 2's collection runs if they exist
#   sbatch slurm/train_fusion.sbatch grpo          GRPO on results/collect_fusion_seed*
# Both write results/train_fusion/selector.pt, which agents/fusion and agents/fusion_sft load.
# Exp. 5 (ontology fields as the encoder's inputs): set STATE=combined. Outputs go to
# results/train_combined/selector.pt (agents/combined); GRPO reads results/collect_combined_seed*.
#   STATE=combined sbatch slurm/train_fusion.sbatch warmstart
#SBATCH --job-name=raser-train-fusion
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=results/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export OMP_NUM_THREADS=8
STAGE="${1:?Usage: sbatch slurm/train_fusion.sbatch warmstart|grpo [extra arguments]}"
shift
STATE="${STATE:-fusion}"
case "$STAGE" in
  warmstart)
    shopt -s nullglob
    runs=(results/collect_raw_seed*)
    echo "Replaying ${#runs[@]} collection runs: ${runs[*]:-none}"
    python scripts/train_fusion.py warmstart --state "$STATE" --data-dir data/swegym --task-list tasks/swegym_valid.json \
      --runs ${runs[@]+"${runs[@]}"} "$@"
    ;;
  grpo)
    python scripts/train_fusion.py grpo --state "$STATE" --data-dir data/swegym --runs results/collect_${STATE}_seed* "$@"
    ;;
  *) echo "Unknown stage $STAGE" >&2; exit 1 ;;
esac
