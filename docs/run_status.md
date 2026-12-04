# Run status: baseline, Exp 4 and Exp 5 (Steven)

The final state of the PACE runs on Steven's account (`sli862`). Last updated: 2026-12-02. **All 9 runs are finished; no jobs are queued.**

All runs come from branch `exp5-combined` (commit `08e6bbc`) in `~/scratch/raser` on PACE (`/storage/ice1/0/4/sli862/raser`), so they share the team's current settings:

| Setting | Value |
|---|---|
| Budget | 50 tool calls, 30-minute safety limit per task, 80 turns |
| Context | 65,536 tokens (`--max-model-len`), 8,192 output tokens |
| Hardware | `ice-gpu,coc-gpu`, first free of `HX00\|A100-80GB\|A100-40GB\|L40S`, 4 CPUs, 48 GB, 4 tasks at a time |
| Sampling | temperature 0.2, as `agents/gemma_baseline`; n-gram speculation off |
| Tasks | the 112 in `tasks/valid_tasks.json`, 3 seeds per condition |

Every part's `run.json` says `git_dirty: true` only because of the untracked SWE-Gym task list `tasks/swegym_valid.json`, which evaluation doesn't read; no tracked file differed from `08e6bbc`.

Earlier runs under the old 32k-context, 15-minute limits (including Exp 4's first `fusion_12b_calls50`, 25.9%) are in `results/old_runs/` on PACE and aren't comparable.

## Results

| Condition | Agent | Runs | Seeds (resolved of 112) | Mean pass rate (95% CI) | Ended at a budget | Archives |
|---|---|---|---|---|---|---|
| Exp 1 baseline | `agents/gemma_baseline` | `baseline_12b_calls50_seed{1,2,3}` | 31, 27, 29 | 25.9% (19.3–33.0%) | 147 of 336 | `reports/baseline_12b_calls50/` |
| Exp 4 learned fusion | `agents/fusion` | `fusion_v2_12b_calls50_seed{1,2,3}` | 33, 29, 33 | 28.3% (20.8–35.7%) | 146 of 336 | `reports/exp4_frozen/` |
| Exp 5 combined | `agents/combined` | `combined_12b_calls50_seed{1,2,3}` | 36, 29, 43 | 32.1% (25.0–39.6%) | 106 of 336 | `reports/exp5_frozen/` |

Full tables are in `reports/paper.md`. The encoders were `results/train_fusion/selector.pt` (Exp 4) and `results/train_combined/selector.pt` (Exp 5, job 7460034); both preflights passed (Exp 5: 7460736; Exp 4: 7460740).

## What the archives contain

One `.tar.gz` per seed with the whole run folder (agent snapshot, `run.json` per part, `task_results.jsonl`, traces, patches, test outputs, logs), except the per-call plugin logs (`part-*/fusion/`, `part-*/combined/`) and the copied encoder weights (`part-*/fusion_encoder.pt`). Those stay in the run folders on PACE.

Recreate the archives on PACE with:
```bash
mkdir -p results/saved && for d in results/{baseline,fusion_v2,combined}_12b_calls50_seed{1,2,3}; do n=$(basename $d); tar -czf results/saved/$n.tar.gz --exclude='part-*/fusion/*' --exclude='part-*/combined/*' --exclude='part-*/fusion_encoder.pt' -C results $n; done
```

## Still open

1. **Endings and GPUs.** Split each condition's budget endings into the 50-call and 30-minute limits, and record each seed's GPU (L40S caveat in `docs/design_decisions.md`). Add both to `reports/paper.md`.
2. **Memory event on Exp 5 seed 3.** Slurm logged one OOM kill in job 7460739 (peak 50.3 GB against the 48 GB limit). Check whether it caused seed 3's one "other" ending.
3. **Plugin health for Exp 5.** Check that there were no plugin errors, that nearly every call got a selection, and that no request went over its limit:
   ```bash
   for s in 1 2 3; do d=results/combined_12b_calls50_seed$s; echo "== seed $s"; python scripts/check_fusion_smoke.py $d --state combined --tasks 112 | grep -E "model calls|First selection|plugin errors|over their limit|outside|vllm|tokenizer|only"; done
   ```
4. **Paired comparisons** (not yet run), for the frozen H1–H3 variants:
   ```bash
   python scripts/analyze_runs.py --condition exp1='results/baseline_12b_calls50_seed*' --condition exp3='results/ontology_v2_12b_calls50_seed*' --condition exp4='results/fusion_v2_12b_calls50_seed*' --condition combined='results/combined_12b_calls50_seed*' --compare exp3:exp1 --compare exp4:exp1 --compare combined:exp1 --compare combined:exp3 --compare combined:exp4
   ```
   Ronald's Exp 3 runs must be extracted from `reports/exp3_frozen/` into `results/` first.
5. **Ronald's test `test_structural_uses_local_graphs` fails on PACE** for `fastapi_14487`, whose run only opened `docs_src/` files, which the benchmark graph doesn't cover. It's an over-strict assertion in his test, unchanged by Exp 5.

**Exp 2 (`raw_state_sft`), partial (2026-12-04):** adapter trained for 0.85 epochs; evaluation seeds 1–2 cover 68 and 69 of 112 tasks (see `reports/paper.md`). **Not run before the deadline:** `fusion_sft` and `combined_sft`, which need that adapter. GRPO for the encoders needs a 4-job collection per experiment. Name both as designed but not run.
