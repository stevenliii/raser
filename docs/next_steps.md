# Next steps

Where each experiment stands and what comes next. Update your section whenever you finish something, start a job or learn something another experiment needs. Decisions and their reasons go in `docs/design_decisions.md`; results go in `reports/paper.md`.

**Final report due:** Friday, December 4, 2026.

Last updated: 2026-12-01.

## Status

| # | Experiment | Owner | Branch | Status |
|---|---|---|---|---|
| 1 | Frozen Gemma, raw state | Ronald | `main` | **Done** with the 4-minute limit: 18.8%. 50-call rerun `baseline_12b_calls50_seed{1,2,3}` queued by Dylan (job 7418352) |
| 2 | Trained raw state (rejection-sampling SFT) | Dylan | `exp2-raw-state` | SWE-Gym tasks ready (236). Collection (7420538), training (7420742) and evaluation (7420743) queued |
| 3 | Ontological state | Ronald | `exp3-ontology-state` | Frozen version 2 built and tested offline. Smoke test queued (job 7444955) |
| 4 | Learned fusion | Steven | `exp4-learned-fusion` | Index built and encoder warm-started on PACE (held-out file@5 61.6% vs 17.4% for cosine retrieval, 23 tasks). Frozen evaluation, 3 seeds, queued on `coc-gpu` (array 7448803). See [Experiment 4](#experiment-4-learned-fusion) |
| 5 | Combined | n/a | not started | Not started; follows Exp 4 |

`exp3-ontology-state` is built on `exp2-raw-state`, which is built on `main`. Start new work from `exp3-ontology-state` until they're merged into `main`.

## Experiment 1

- Get Dylan's `baseline_12b_calls50` archives when they finish and add them to `reports/`. Every later comparison uses them.

## Experiment 2

- Check that collection yields at least 50 usable SFT examples; training stops below that. If short, collect more samples per task.
- When training works, evaluate 3 seeds and archive them.
- Share the collection run folders and the SWE-Gym task file with Ronald for trained Exp 3.

## Experiment 3

1. **Smoke test** (job 7444955): `rich_2725` and `rich_4079`, the two tasks with the largest requests. Check `vllm.log` for context errors, `results/ontology_v2_smoke/part-001/ontology/*.jsonl` for the states (readable tags, code views, `request_tokens`), and that both tasks ran without harness errors.
2. **If it passes, queue 3 seeds each:**
   - `AGENT=agents/ontology RUN_PREFIX=ontology_v2_12b_calls50 sbatch --array=1-3 slurm/baseline.sbatch`
   - `AGENT=agents/ontology_flat RUN_PREFIX=ontology_flat_v2_12b_calls50 sbatch --array=1-3 slurm/baseline.sbatch`
   
   If a bug is found mid-run, cancel, **delete the run folders** and resubmit; resuming would mix versions.
3. **Analyze** against `baseline_12b_calls50` with `scripts/analyze_runs.py`: ontology vs raw (H1, frozen), flat vs raw (information), ontology vs flat (representation). Archive runs to `reports/`.
4. **Optional, trained Exp 3:** when Exp 2's collection and training work, re-render its successful runs in the ontology format (`OntologyState.record` replays them, as `tests/test_ontology_state.py` does), train a LoRA with the same `train_sft.py` settings, evaluate 3 seeds with the ontology agent plus adapter.

## Experiment 4: learned fusion

Branch `exp4-learned-fusion`, built on `exp3-ontology-state`. Reasons for each choice are in `docs/design_decisions.md` under "Experiments 4 and 5".

**What it is (as built).** The fusion encoder `E_φ` (`learned_fusion/encoder.py`, wrapping the milestone's `CrossAttentionFusion` and `ContextSelector`) cross-attends from the agent's state to the repository's code:
- **Query side:** the issue in chunks, code the agent viewed or edited, its last 8 actions and the latest tool output. Each item is a mean-pooled Gemma token embedding with a learned type tag.
- **Key side:** code entities from the task's own index (`scripts/build_code_index.py`): a cosine-retrieval pool plus entities in files the agent opened, their call-graph neighbours and entities named in the issue. Each has learned structural flags.
- **What reaches Gemma:** `E_φ` scores every candidate, and the top 5 go into the request as a `<repository_context>` field of the latest tool result (`scripts/fusion_state.py`). So `z_t` reaches the policy as selected text, not as soft-prompt vectors.
- **Everything else** matches the raw-state baseline, including compaction: system prompt, tools, budgets, sampling and GPU list.

**Training** (`scripts/train_fusion.py`, CPU only, Gemma frozen):
1. **Warm start:** supervised localization on SWE-Gym. The labels are the entities each reference patch changes. The states are the first call, plus states replayed from Exp 2's collection traces if they exist. 10% of tasks are held out; held-out recall@k is reported for the encoder and for plain cosine retrieval.
2. **GRPO (optional, if time allows):** sample the encoder's selections in G = 4 runs per task, then apply GRPO's clipped surrogate to the selection log-probabilities, with group-relative advantages from the 0/1 resolution reward. LoRA isn't updated.

**Runbook on PACE** (all from `~/scratch/raser` on branch `exp4-learned-fusion`):

| Step | Command | Needs | Time |
|---|---|---|---|
| 0. SWE-Gym data | Copy Dylan's `data/swegym`, `envs_swegym`, `tasks/swegym_valid.json` (and `results/collect_raw_seed*` once collected), or rebuild: `jid=$(sbatch --parsable slurm/prepare_swegym.sbatch); sbatch --dependency=afterok:$jid slurm/validate_swegym.sbatch` | | CPU, several hours if rebuilt |
| 1. Index | `sbatch slurm/build_fusion_index.sbatch` | QAT weights, `data/snapshots`, step 0 | CPU, about 1 hour |
| 2. Warm start | `sbatch slurm/train_fusion.sbatch warmstart` | Step 1 | CPU, under 1 hour |
| 2b. Preflight | `sbatch slurm/preflight_fusion.sbatch`; the log must end with `Preflight passed` | Step 2 | CPU, a few minutes |
| 3. Smoke test | `AGENT=agents/fusion RUN_NAME=fusion_smoke sbatch -t 01:30:00 slurm/baseline.sbatch --task-ids rich_2725 rich_4079`, then `python scripts/check_fusion_smoke.py results/fusion_smoke --tasks 2` | Step 2 | GPU, about 1 hour |
| 4. Frozen evaluation | `AGENT=agents/fusion RUN_PREFIX=fusion_12b_calls50 sbatch --array=1-3 slurm/baseline.sbatch` | Smoke test passed | GPU, about 3–4 hours per seed |
| 5. H2 evaluation | `cp -r agents/raw_state_sft/adapters agents/fusion_sft/`, then `AGENT=agents/fusion_sft RUN_PREFIX=fusion_sft_12b_calls50 sbatch --array=1-3 slurm/baseline.sbatch` | Exp 2's adapter | GPU, about 3–4 hours per seed |
| 6. GRPO, optional | `python scripts/train_fusion.py grpo-tasks --runs results/collect_raw_seed*`, `sbatch --array=1-4 slurm/collect_fusion.sbatch`, then `sbatch slurm/train_fusion.sbatch grpo`, then repeat steps 3–5 with new run names | Step 2 | GPU, 4 jobs of up to 8 hours |

**Comparisons:**
- `fusion` vs `baseline_12b_calls50` (Exp 1): frozen variant, like Exp 3's frozen run.
- `fusion_sft` vs `raw_sft_12b_calls50` (Exp 2): H2 proper. Both use the same adapter, so the fusion state is the only difference.
- Offline: held-out localization recall@k on SWE-Gym, learned vs cosine (`results/train_fusion/warmstart_summary.json`). This is a result even if the GPU runs don't finish.

```bash
python scripts/analyze_runs.py \
  --condition exp1=results/baseline_12b_calls50_seed* --condition fusion=results/fusion_12b_calls50_seed* \
  --condition exp2=results/raw_sft_12b_calls50_seed* --condition fusion_sft=results/fusion_sft_12b_calls50_seed* \
  --compare fusion:exp1 --compare fusion_sft:exp2
```

**Known caveats for the paper:**
- The encoder is trained with Gemma frozen, not jointly with LoRA as the proposal says.
- `z_t` is a discrete selection of code shown as text.
- The embeddings are mean token embeddings, not a trained code-embedding model.
- The GRPO collection uses the frozen policy even when the evaluation uses Exp 2's adapter.
- Each call's encoder inputs and selection are logged in `<run>/part-*/fusion/<task>.jsonl`.

**For Exp 5:** reuse `FusionEncoder` with the query items taken from `OntologyState.select()` (one type per ontology field) instead of `Recorder.context_items()`.

## Experiment 5: combined

- Same fusion encoder as Exp 4, but its inputs are the five ontology fields. `OntologyState.select()` in `scripts/ontology_state.py` already returns the items per field, ready to embed.
- Depends on Exp 4's fusion machinery working.

## Final report

- Fix what the milestone lost points for: the 4–5 page limit, the title still saying "proposal", and implementation detail (`reports/paper.md` has most of it).
- Report frozen and trained results separately, and name anything designed but not run, with the reason.
