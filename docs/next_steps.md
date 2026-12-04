# Next steps

Where each experiment stands and what comes next. Update your section whenever you finish something, start a job or learn something another experiment needs. Decisions and their reasons go in `docs/design_decisions.md`; results go in `reports/paper.md`.

**Final report due:** Friday, December 4, 2026.

Last updated: 2026-12-02.

## Status

| # | Experiment | Owner | Branch | Status |
|---|---|---|---|---|
| 1 | Frozen Gemma, raw state | Ronald, Steven (50-call rerun) | `main` | **Done.** 4-minute limit: 18.8%. 50 calls, 30 minutes, 65k context: **25.9%** (`baseline_12b_calls50`, 3 seeds, 2026-12-02, Steven). Archives in `reports/baseline_12b_calls50/` |
| 2 | Trained raw state (rejection-sampling SFT) | Dylan | `main` | **Partial (2026-12-04).** Collection 126/472 resolved; adapter trained 0.85 epochs (job 7485571); evaluation seeds 1–2 cover 68 and 69 tasks (13 and 12 resolved), most runs ending at the 30-minute limit because the adapter made the model verbose. Results in `reports/paper.md`, archives in `reports/exp2_partial/`. Adapter on PACE only (`agents/raw_state_sft/adapters/raw_sft`, about 250 MB) |
| 3 | Ontological state | Ronald | `exp3-ontology-state` | **Frozen version 2 done** (all 6 seeds, 2026-12-02). Ontology 29.8% vs flat 29.8% (paired +0.0, CI −3.9 to +4.2). Results in `reports/paper.md`, archives in `reports/exp3_frozen/`. Paired vs the 50-call raw baseline (25.9%): ontology +3.9 points (95% CI −0.9 to +8.6), flat +3.9 (−0.6 to +8.3); not significant. See "Paired comparisons of the frozen conditions" in `reports/paper.md` |
| 4 | Learned fusion | Steven | `main` | **Frozen runs done** under 65k/30 minutes (2026-12-02): `fusion_v2_12b_calls50`, **28.3%** (3 seeds). Paired vs raw: +2.4 points (95% CI −2.1 to +6.8), not significant. Results in `reports/paper.md`, archives in `reports/exp4_frozen/`. Trained variant (`fusion_sft`) not run: needs Exp 2's adapter |
| 5 | Combined | Steven | `main` | **Frozen runs done** under 65k/30 minutes (2026-12-02): `combined_12b_calls50`, **32.1%** (3 seeds). Paired: +6.2 vs raw (+2.4 to +10.4, significant), +2.4 vs ontology and +3.9 vs fusion (both include 0). Results in `reports/paper.md`, archives in `reports/exp5_frozen/`. One memory event in seed 3 to examine |

`exp3-ontology-state` (which includes `exp2-raw-state`) was merged into `main` on 2026-12-02, so `main` has the Exp 2 pipeline, the ontology state and the frozen Exp 3 results. `exp5-combined` (which includes `exp4-learned-fusion`) was merged into `main` the same way later that day, with Exps 4 and 5 and the 50-call baseline results. `exp3-ontology-state`, `exp4-learned-fusion` and `exp5-combined` add nothing beyond `main`. Start new work from `main`.

## Experiment 1

- **50-call baseline done (2026-12-02, Steven):** `baseline_12b_calls50_seed{1,2,3}`, 25.9%, run from `exp5-combined` under the same limits (50 calls, 30 minutes, 65,536 tokens), GPU list (`HX00|A100-80GB|A100-40GB|L40S`) and partitions (`ice-gpu,coc-gpu`) as the Exp 3 runs. Results in `reports/paper.md`, archives in `reports/baseline_12b_calls50/`. This is the reference for the frozen variants of H1–H3. Dylan's held job 7418352 and the old 32k/15-minute seed 1 (`baseline_ctx32k_15min_seed1`) aren't needed.
- **Still to add to the paper:** the split of budget endings into 50 calls vs 30 minutes, and each seed's GPU.

## Experiment 2

- Check that collection yields at least 50 usable SFT examples; training stops below that. If short, collect more samples per task.
- When training works, evaluate 3 seeds and archive them.
- Share the collection run folders and the SWE-Gym task file with Ronald for trained Exp 3.

## Experiment 3

**Limits:** keep 65,536 tokens and 30 minutes (decided 2026-11-30). If time runs short, cut seeds, not limits: drop flat seeds 2–3 first, then ontology seed 3, so every run stays comparable.

1. **Smoke test** (job 7444955, with the check 7445557 gating the 6 seeds automatically): `rich_2725` and `rich_4079`, the two tasks with the largest requests. Check `vllm.log` for context errors, `results/ontology_v2_smoke/part-001/ontology/*.jsonl` for the states (readable tags, code views, `request_tokens`), and that both tasks ran without harness errors.
2. **If it passes, queue 3 seeds each:**
   - `AGENT=agents/ontology RUN_PREFIX=ontology_v2_12b_calls50 sbatch --array=1-3 slurm/baseline.sbatch`
   - `AGENT=agents/ontology_flat RUN_PREFIX=ontology_flat_v2_12b_calls50 sbatch --array=1-3 slurm/baseline.sbatch`
   
   If a bug is found mid-run, cancel, **delete the run folders** and resubmit; resuming would mix versions.
3. ~~**Analyze** against `baseline_12b_calls50`~~: done 2026-12-02 for all frozen conditions (H1–H3); results in `reports/paper.md` under "Paired comparisons of the frozen conditions".
4. **Analysis caveat (L40S):** on the L40S, 8–17% of runs hit the 30-minute limit. Report each condition's time-limit hits and GPUs, and also compare only on tasks where neither run timed out.
5. **Optional, after the full set: fast-GPU check.** Rerun 1 seed each of ontology, flat and the raw baseline with `sbatch --constraint="HX00|A100-80GB|A100-40GB" ...` (no L40S), under new run names (for example `ontology_v2_fastgpu_seed1`), and check the ranking holds.
6. **Optional, trained Exp 3:** when Exp 2's collection and training work, re-render its successful runs in the ontology format (`OntologyState.record` replays them, as `tests/test_ontology_state.py` does), train a LoRA with the same `train_sft.py` settings, evaluate 3 seeds with the ontology agent plus adapter.

## Experiment 4: learned fusion

On `main` since 2026-12-02 (built on branch `exp4-learned-fusion`). Reasons for each choice are in `docs/design_decisions.md` under "Experiments 4 and 5".

**What it is (as built).** The fusion encoder `E_φ` (`learned_fusion/encoder.py`, wrapping the milestone's `CrossAttentionFusion` and `ContextSelector`) cross-attends from the agent's state to the repository's code:
- **Query side:** the issue in chunks, code the agent viewed or edited, its last 8 actions and the latest tool output. Each item is a mean-pooled Gemma token embedding with a learned type tag.
- **Key side:** code entities from the task's own index (`scripts/build_code_index.py`): a cosine-retrieval pool plus entities in files the agent opened, their call-graph neighbours and entities named in the issue. Each has learned structural flags.
- **What reaches Gemma:** `E_φ` scores every candidate, and the top 5 go into the request as a `<repository_context>` field of the latest tool result (`scripts/fusion_state.py`). So `z_t` reaches the policy as selected text, not as soft-prompt vectors.
- **Everything else** matches the raw-state baseline, including compaction: system prompt, tools, budgets, sampling and GPU list.

**Training** (`scripts/train_fusion.py`, CPU only, Gemma frozen):
1. **Warm start:** supervised localization on SWE-Gym. The labels are the entities each reference patch changes. The states are the first call, plus states replayed from Exp 2's collection traces if they exist. 10% of tasks are held out; held-out recall@k is reported for the encoder and for plain cosine retrieval.
2. **GRPO (optional, if time allows):** sample the encoder's selections in G = 4 runs per task, then apply GRPO's clipped surrogate to the selection log-probabilities, with group-relative advantages from the 0/1 resolution reward. LoRA isn't updated.

**Runbook on PACE** (all from `~/scratch/raser` on `main`):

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
  --condition exp1=results/baseline_12b_calls50_seed* --condition fusion=results/fusion_v2_12b_calls50_seed* \
  --condition exp2=results/raw_sft_12b_calls50_seed* --condition fusion_sft=results/fusion_sft_12b_calls50_seed* \
  --compare fusion:exp1 --compare fusion_sft:exp2
```

**Known caveats for the paper:**
- The encoder is trained with Gemma frozen, not jointly with LoRA as the proposal says.
- `z_t` is a discrete selection of code shown as text.
- The embeddings are mean token embeddings, not a trained code-embedding model.
- The GRPO collection uses the frozen policy even when the evaluation uses Exp 2's adapter.
- Each call's encoder inputs and selection are logged in `<run>/part-*/fusion/<task>.jsonl`.

**Limits (2026-12-01).** The first frozen runs `fusion_12b_calls50_seed{1,2,3}` (25.9%) used the old 32,768-token context and 15-minute limit; they're kept on PACE in `results/old_runs/` and aren't comparable. The rerun under 65k/30 minutes, `fusion_v2_12b_calls50`, is what the paper reports.

**Done (2026-12-02):** `fusion_v2_12b_calls50_seed{1,2,3}`, all 112 tasks per seed: **28.3%** (95% CI 20.8–35.7%). Results in `reports/paper.md`, archives in `reports/exp4_frozen/`. Not run: `fusion_sft` (needs Exp 2's adapter) and GRPO.

## Experiment 5: combined

On `main` since 2026-12-02 (built on branch `exp5-combined`, which merged Exp 4 into `exp3-ontology-state`). Reasons for each choice are in `docs/design_decisions.md` under "Experiments 4 and 5".

**What it is (as built).** `agents/combined` uses `scripts/combined_state.py`:
- **The state is Exp 3's,** unchanged: the task prompt, an `<agent_state>` block with the five fields, and the last 6 raw turns. No compaction. Same prompt, tools, sampling, budgets (50 calls, 30 minutes) and GPU list as `agents/ontology`.
- **The fusion encoder reads the ontology fields:** each field's items are embedded (Gemma token-embedding means, as in Exp 4) and tagged with their field, one context type per field. `f_task` also gets the issue text in chunks, as in Exp 4. The candidates are the same code entities, pool and flags as Exp 4.
- **Its selection goes inside the state:** the top 5 entities become a sixth section, `<selected_code>`, after the five fields. The guide line names it.
- **Fitting:** the whole request is counted with Gemma's tokenizer against the limit `run_eval.py` derives from the 65k context. The fields shrink first; entities are dropped only if the fields are at their floor.
- **Logs:** `<run>/part-*/combined/<task>.jsonl` holds Exp 3's fields (state text, request size, raw turns kept) and Exp 4's (encoder inputs, pool, flags, selection).

**Training:** the same `scripts/train_fusion.py` with `--state combined` (`STATE=combined` for the Slurm job). It trains a separate encoder with the five ontology types, written to `results/train_combined/`. Exp 4's encoder can't be reused: its context types differ, and both installs refuse the wrong kind. SWE-Gym tasks have no benchmark graph, so in training `f_structural` comes from a graph built from the code index. Evaluation uses only the benchmark graphs, exactly as Exp 3.

**Runbook on PACE** (from the repo on `main`, after Exp 4's steps 0–1, which build the indexes Exp 5 reuses):

| Step | Command | Needs | Time |
|---|---|---|---|
| 1. Tests | `python -m pytest tests/test_combined_state.py tests/test_fusion_state.py tests/test_ontology_state.py -q` | | CPU, 1 minute |
| 2. Warm start | `STATE=combined sbatch slurm/train_fusion.sbatch warmstart` | Indexes in `data/fusion_index` and `data/swegym/fusion_index` | CPU, about 1 hour |
| 3. Preflight | `sbatch slurm/preflight_combined.sbatch`; the log must end with `Preflight passed` | Step 2 | CPU, a few minutes |
| 4. Smoke test | `AGENT=agents/combined RUN_NAME=combined_smoke sbatch -t 01:30:00 slurm/baseline.sbatch --task-ids rich_2725 rich_4079`, then `python scripts/check_fusion_smoke.py results/combined_smoke --tasks 2 --state combined` | Step 3 | GPU, about 1 hour |
| 5. Frozen evaluation | `AGENT=agents/combined RUN_PREFIX=combined_12b_calls50 sbatch --array=1-3 slurm/baseline.sbatch` | Smoke test passed | GPU, up to 8 hours per seed |
| 6. With Exp 2's adapter, optional | `mkdir -p agents/combined_sft/adapters && cp -r agents/raw_state_sft/adapters/raw_sft agents/combined_sft/adapters/`, then `AGENT=agents/combined_sft RUN_PREFIX=combined_sft_12b_calls50 sbatch --array=1-3 slurm/baseline.sbatch` | Exp 2's adapter | GPU |
| 7. GRPO, optional | `AGENT=agents/collect_combined RUN_PREFIX=collect_combined sbatch --array=1-4 slurm/collect_fusion.sbatch`, then `STATE=combined sbatch slurm/train_fusion.sbatch grpo`, then repeat steps 3–5 with new run names | Step 2, `tasks/swegym_grpo.json` | GPU, 4 jobs of up to 8 hours |

**Comparisons (H3, inference-only):** `combined` vs `ontology_v2` (Exp 3) and vs `fusion_v2` (Exp 4 rerun under the same limits), paired per task. All three must use 65k/30 minutes and the same GPU list.

```bash
python scripts/analyze_runs.py \
  --condition exp3=results/ontology_v2_12b_calls50_seed* --condition exp4=results/fusion_v2_12b_calls50_seed* \
  --condition combined=results/combined_12b_calls50_seed* --condition exp1=results/baseline_12b_calls50_seed* \
  --compare combined:exp3 --compare combined:exp4 --compare combined:exp1
```

**Done (2026-12-02):** `combined_12b_calls50_seed{1,2,3}`, all 112 tasks per seed: **32.1%** (95% CI 25.0–39.6%). Results in `reports/paper.md`, archives in `reports/exp5_frozen/`. Not run: `combined_sft` (needs Exp 2's adapter) and GRPO. To examine: the out-of-memory kill in seed 3's first job (7460739), and whether it caused seed 3's one "other" ending.

**Known caveats for the paper:**
- **Frozen Gemma, not the proposal's pipeline.** Like Exps 3 and 4, the encoder is trained with Gemma frozen; the proposal's version is SFT, then the combined state, then GRPO on LoRA. `agents/combined_sft` adds Exp 2's adapter, but that adapter was trained on raw-state transcripts.
- **The fusion adds to the ontology state rather than replacing it.** `<selected_code>` is a sixth section next to Exp 3's five fields. So "combined" is Exp 3's information plus a learned selection over the repository, steered by the ontology fields.
- **The encoder reads each field at its full budget,** even on calls where the model sees the fields shortened to fit.
- **Training/evaluation mismatch in `f_structural`:** SWE-Gym's graph comes from the code index; evaluation uses the benchmark's graphs.

## Final report

- Fix what the milestone lost points for: the 4–5 page limit, the title still saying "proposal", and implementation detail (`reports/paper.md` has most of it).
- Report frozen and trained results separately, and name anything designed but not run, with the reason.
