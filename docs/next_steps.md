# Next steps

Where each experiment stands and what comes next. Update your section whenever you finish something, start a job or learn something another experiment needs. Decisions and their reasons go in `docs/design_decisions.md`; results go in `reports/paper.md`.

**Final report due:** Friday, December 4, 2026.

Last updated: 2026-12-02.

## Status

| # | Experiment | Owner | Branch | Status |
|---|---|---|---|---|
| 1 | Frozen Gemma, raw state | Ronald | `main` | **Done** with the 4-minute limit: 18.8%. 50-call run: seed 1 got 22.3% under the old 32k/15-minute limits and must be rerun; Dylan is holding seeds 2–3 (job 7418352) while Exp 2 runs |
| 2 | Trained raw state (rejection-sampling SFT) | Dylan | `exp2-raw-state` | Current team focus. SWE-Gym tasks ready (236). Collection (7443774, 4 jobs), training (7420742) and evaluation (7420743) queued |
| 3 | Ontological state | Ronald | `exp3-ontology-state` | **Frozen version 2 done** (all 6 seeds, 2026-12-02). Ontology 29.8% vs flat 29.8% (paired +0.0, CI −3.9 to +4.2). Results in `reports/paper.md`, archives in `reports/exp3_frozen/`. Waiting on the 50-call raw baseline for H1 |
| 4 | Learned fusion | (Exp 4 owner) | not started | Not started. See [Experiment 4](#experiment-4-learned-fusion) |
| 5 | Combined | n/a | not started | Not started; follows Exp 4 |

`exp3-ontology-state` (which includes `exp2-raw-state`) was merged into `main` on 2026-12-02, so `main` has the Exp 2 pipeline, the ontology state and the frozen Exp 3 results. Start new work from `main`.

## Experiment 1

- **Baseline rerun needed (blocks every Exp 3 comparison).** The 50-call baseline has to be rerun under the 65,536-token, 30-minute limits, because the Exp 3 runs use them:
  - **Seed 1:** rerun. The old run (22.3%, 32k context and 15 minutes) is kept on Dylan's PACE account as `results/baseline_ctx32k_15min_seed1` and isn't comparable.
  - **Seeds 2–3:** Dylan's job 7418352, held while Exp 2 runs. Release with `scontrol release 7418352` on his account.
  - **Who:** a groupmate other than Dylan is running it (2026-12-01). Run it from `main` (or `exp3-ontology-state`, which is identical) with `sbatch --array=1-3 slurm/baseline.sbatch`, so the code, limits (50 calls, 30 minutes, 65,536 tokens), GPU list (`HX00|A100-80GB|A100-40GB|L40S`) and partitions (`ice-gpu,coc-gpu`) match the Exp 3 runs exactly. Each seed takes about 8 hours on an L40S, so add a resume job per seed: `sbatch --dependency=afternotok:<seed job> --array=<seed> slurm/baseline.sbatch`.
  - **Share:** the 3 run folders as archives (`tar -czf ... -C results baseline_12b_calls50_seed<N>`), so the Exp 3 comparisons can run.
  - **Then:** archive the 3 seeds to `reports/` and run the Exp 3 comparisons.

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
3. **Analyze** against `baseline_12b_calls50` with `scripts/analyze_runs.py`: ontology vs raw (H1, frozen), flat vs raw (information), ontology vs flat (representation). Archive runs to `reports/`.
4. **Analysis caveat (L40S):** on the L40S, 8–17% of runs hit the 30-minute limit. Report each condition's time-limit hits and GPUs, and also compare only on tasks where neither run timed out.
5. **Optional, after the full set: fast-GPU check.** Rerun 1 seed each of ontology, flat and the raw baseline with `sbatch --constraint="HX00|A100-80GB|A100-40GB" ...` (no L40S), under new run names (for example `ontology_v2_fastgpu_seed1`), and check the ranking holds.
6. **Optional, trained Exp 3:** when Exp 2's collection and training work, re-render its successful runs in the ontology format (`OntologyState.record` replays them, as `tests/test_ontology_state.py` does), train a LoRA with the same `train_sft.py` settings, evaluate 3 seeds with the ontology agent plus adapter.

## Experiment 4: learned fusion

**What it is:** a cross-attention encoder `E_φ` combines separate inputs (the issue, embeddings of the code being worked on, the dependency graph around it, the action history) into a few vectors `z_t` placed before Gemma's text input. The encoder and Gemma's LoRA train together. H2: it beats trained raw state (Exp 2).

**What it depends on:**
- **Training data:** Exp 2's successful SWE-Gym runs. Never train on the 112 evaluation tasks.
- **Code embeddings for the training tasks:** SWE-Gym tasks have no graphs or embeddings, so they must be built.
- **Comparison point:** trained Exp 2.
- **Not** on Exp 3. Exp 5 needs both.

**What's already known:**
- **Benchmark embeddings:** `data/embeddings/<repo>_<commit>.npz` on PACE (127 files), one 256-dimensional float32 vector per entity, keyed by dotted name such as `security.tutorial002_py310.User`. Which model made them isn't documented, so SWE-Gym can't get matching ones. Plan to compute your own embeddings for every task with one model (a small open code-embedding model, or Gemma's own hidden states).
- **Graphs:** `data/graphs/<repo>_<commit>.json`, nodes with a dotted `name` and source `text`, edges of type `calls`. Each edge is stored in both directions, so direction isn't reliable. `scripts/ontology_state.py`'s `CodeGraph` already loads them and maps file paths to module names, including `src/` layouts.
- **Harness tools** already use both (`get_code_neighbors`, `search_similar_code`, `get_code_subgraph`); see `data/HARNESS_README.md` on PACE.
- **The milestone's Figure 3** showed a `CrossAttentionFusion` module, but that code isn't in the repo. Ask whoever wrote it.

**The biggest risk: getting vectors into Gemma.** The harness talks to vLLM through text chat with tool calls (LiteLLM), so a fusion agent can't be evaluated as a plugin. vLLM has a prompt-embeddings option, but whether vLLM 0.19 accepts them for Gemma 4, and how to combine them with chat templates and tool-call parsing, is untested.

**Suggested order:**
1. **Test serving first** (one short GPU job): can vLLM 0.19 take prompt embeddings for Gemma 4 and return a normal completion? The answer decides the scope below.
2. **Build the encoder and its inputs**, testable offline on the evaluation tasks' embeddings (testing, not training).
3. **Compute embeddings** for SWE-Gym and the evaluation tasks with one model.
4. **Train** on Exp 2's collected runs once they exist.

**Realistic scope by Friday:**

| Version | Requires | Realistic? |
|---|---|---|
| Full: encoder + LoRA trained together, evaluated on the 112 tasks | Vectors through the harness, training data, about a day of GPU time | Very unlikely |
| Offline: train the encoder with frozen Gemma on the SFT data, report held-out loss | Encoder, embeddings, Exp 2's collection | Possible if the collection lands soon |
| Design and feasibility: architecture, the serving test result, a working encoder | Steps 1 and 2 | Yes |

## Experiment 5: combined

- Same fusion encoder as Exp 4, but its inputs are the five ontology fields. `OntologyState.select()` in `scripts/ontology_state.py` already returns the items per field, ready to embed.
- Depends on Exp 4's fusion machinery working.

## Final report

- Fix what the milestone lost points for: the 4–5 page limit, the title still saying "proposal", and implementation detail (`reports/paper.md` has most of it).
- Report frozen and trained results separately, and name anything designed but not run, with the reason.
