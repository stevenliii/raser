# Experimental data for the paper

Data collected so far for *Learning Structured State Representations for Local Reinforcement Learning-Based Software Engineering Agents*, and the data still needed to test H1–H3. Numbers come from the archives in `reports/baseline_12b/` and from `scripts/analyze_runs.py`. Update this file as each experiment finishes.

Last updated: 2026-12-04.

## Status by hypothesis

| Item | Needs | Status |
|---|---|---|
| Exp. 1, frozen Gemma (reference point) | 3 seeds × 112 tasks, 50-call budget | **Done.** 4-minute budget: 18.8%. 50 calls, 30 minutes, 65k context (the limits every later condition uses): **25.9%**, 3 seeds (2026-12-02). See [Exp. 1, 50-call budget](#exp-1-50-call-budget-done-2026-12-02) |
| Exp. 2, raw-state SFT + GRPO | Training pipeline, then 3 seeds × 112 tasks | **Partial (2026-12-04).** Rejection-sampling SFT only (no GRPO): adapter trained for 0.85 epochs; 2 evaluation seeds cover 68 and 69 of the 112 tasks before the 8-hour job limit. 13/68 and 12/69 resolved; paired against frozen raw (Exp. 1) on the 69 shared tasks: **−9.2 points** (95% CI −16.2 to −2.9, sign test p = 0.027). See [Exp. 2](#exp-2-raw-state-fine-tuning-partial-results-2026-12-04) |
| H1, ontological > raw | Exp. 3 vs Exp. 2, paired per task | Trained Exp. 3 not started. **Frozen variant done:** ontology 29.8%, flat 29.8% (Exp. 3) vs raw 25.9% (Exp. 1, same limits). Paired: ontology +3.9 points over raw (95% CI −0.9 to +8.6), flat +3.9 (−0.6 to +8.3), ontology vs flat +0.0. Positive but not significant; see [paired comparisons](#paired-comparisons-of-the-frozen-conditions-2026-12-02) |
| H2, fusion > raw | Exp. 4 vs Exp. 2, paired per task | Trained variant (Exp. 2's adapter) not run. **Frozen variant done** under 65k/30 minutes: fusion 28.3% vs raw 25.9% (Exp. 1). Paired: +2.4 points (95% CI −2.1 to +6.8), not significant; see [paired comparisons](#paired-comparisons-of-the-frozen-conditions-2026-12-02). See [Exp. 4](#exp-4-learned-fusion-frozen-runs-done) |
| H3, combined > both | Exp. 5 vs Exp. 3 and Exp. 4, paired per task | **Frozen variant done:** combined 32.1% vs ontology 29.8% (Exp. 3) and fusion 28.3% (Exp. 4), all under 65k/30 minutes. Paired: +2.4 over ontology (−1.8 to +6.5) and +3.9 over fusion (−0.3 to +8.0), so H3 is not supported; combined vs raw is +6.2 (+2.4 to +10.4), the only significant gain. See [paired comparisons](#paired-comparisons-of-the-frozen-conditions-2026-12-02). See [Exp. 5](#exp-5-combined-state-frozen-runs-done) |

Each comparison should report resolution rate, tool calls per issue and localization recall@k, plus the paired statistics described in [Analysis](#analysis-method).

## Design decisions (2026-11-30)

These changes from the proposal were made to fit the remaining time and PACE's GPU limits. The report should state them.

| Question | Decision | Reason | Effect on the paper |
|---|---|---|---|
| Frozen-model ontology run | Run Exp. 3's ontological state on frozen Gemma (no SFT or GRPO), queued after the 50-call baseline, as `agents/ontology/` | It needs no training code, so it gives a raw vs ontological comparison soonest | Tests an **inference-only variant of H1**, compared with Exp. 1. It does not test H2 or H3, which need the fusion encoder. Report it separately from the trained Exp. 3 |
| Exp. 2 training method | **Rejection-sampling fine-tuning first:** run the agent on training tasks, keep the successful runs, and train LoRA on them. Add GRPO steps only if time allows | One GRPO update needs a group of full 50-call runs per task, which takes hours of GPU time per step on PACE | Uses the same 0/1 resolution reward, but it's offline and filtered, not online GRPO. Describe it as an approximation of GRPO unless GRPO steps are added |
| Training data | **A SWE-Gym subset**, never the 112 evaluation tasks | Training on the evaluation tasks would leak the test set. Only 14 of the 112 give mixed rewards anyway | SWE-Gym tasks need their own package environments and code graphs. The cross-repository rotation in Section 4.1 is dropped; the 112 tasks remain the evaluation set |
| Model | **Gemma 4 12B** (`gemma-4-12b-it-qat-w4a16-ct`), the same as Exp. 1 | Keeps Exp. 2–5 directly comparable with the baseline | LoRA has to train on top of the 4-bit QAT checkpoint (QLoRA-style). vLLM can already serve the adapter for evaluation |
| Focus | **Exp. 2 first** (2026-11-30, evening). Baseline seeds 2–3 and the ontology jobs are held (`scontrol hold`, still queued), and collection starts without waiting for them | Exp. 2's chain (collection, training, evaluation) is the longest, and the 3-GPU limit can't fit everything at once | Exp. 1 and the H1 variant finish later. Release them with `scontrol release 7418352 7420536 7420537` |
| Limits | **65,536-token context and 30 minutes per task** for every run from now on (was 32,768 and 15). Output stays at 8,192 tokens | Baseline seed 1 lost 14 of 112 runs to a full context and 19 to the 15-minute limit, all unresolved. Output stays at 8,192 because the thinking budget alone is 4,096 | Seed 1 is no longer comparable and must be rerun. It also removes an unfair edge for the ontology agent, whose short prompt never filled the context |
| Partitions | **`ice-gpu,coc-gpu`** for every GPU job (2026-12-01), so each starts on whichever has room first | `coc-gpu` has A100, L40S and A40 nodes and a higher scheduling tier (10 vs 2), shared by all CoC users up to 56 GPUs | Same GPU types and settings, so results are unaffected |
| GPU | **First free H100, H200, A100 80 GB or L40S** (constraint `HX00\|A100-80GB\|L40S`), 4 CPUs, 48 GB, 4 tasks at a time, for the 50-call baseline, ontology and Exp. 2 evaluation. Broadened from H100/H200 only on 2026-11-30, while the jobs were still queued | Our fair-share priority was about 0.01, so jobs restricted to H100/H200 waited overnight without starting. More GPU types give the scheduler more nodes to place them on | Runs end at 50 tool calls, so outcomes shouldn't depend on GPU speed. Each run's GPU is logged, and results are checked by GPU type. The 4-minute runs used an A100 |

## Setup

### Benchmark and validation

The benchmark is the Gemma 4 Developer Agent competition's 129 public tasks, created between 2023-07-29 and 2026-06-20. A task is valid if its reference patch passes the verification tests and an empty patch fails them, using per-task package environments (below).

| Repository | Public tasks | Valid tasks |
|---|---|---|
| fastapi/fastapi | 67 | 61 |
| Textualize/rich | 48 | 45 |
| psf/requests | 13 | 5 |
| encode/httpx | 1 | 1 |
| **Total** | **129** | **112** |

The valid list is `tasks/valid_tasks.json`. Many of the 17 excluded tasks need network access, which the offline sandbox blocks. The reference patches change a median of 1 non-test file: 81 of the 112 tasks change 1 file, 16 change 2, and 15 change 3 to 26.

### Environment

- **Sandbox:** the competition's offline image (`docker/Dockerfile`), run with Podman on PACE ICE. It differs from Kaggle's setup in three ways:
  - pytest is pinned
  - the task's code comes first on `PYTHONPATH`
  - each task gets its own packages
  
  Podman on PACE doesn't enforce the sandbox's 4 GB and 2 CPU limits; network blocking works. Local scores therefore aren't directly comparable to Kaggle's leaderboard.
- **Per-task packages:** `scripts/build_task_envs.py` resolves each task's requirements to the versions available on the task's date. In the 2026-11-27 build, 124 tasks used that date cutoff and 5 needed relaxed pins.
- **Pipeline check (2026-11-27):** on `rich_3278` and `rich_3521`, the reference patches resolved 2/2 and empty patches 0/2.

### Agent and model (Exp. 1)

| Setting | Value |
|---|---|
| Model | `gemma-4-12b-it-qat-w4a16-ct` (Gemma 4 12B, 4-bit QAT), served by vLLM 0.19.1 |
| Harness | `swegemma` 0.2.11, `adk_submission` 0.2.13, `google-adk` 1.36.1 |
| Tools | `run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch`, `get_code_neighbors`, `search_similar_code`, `get_code_subgraph` |
| State | Raw text: system prompt, issue, and the linear transcript of tool calls and outputs. ADK compacts events every 15 turns. No in-context examples are retrieved |
| Sampling | temperature 0.2, top-p 0.95, up to 8192 output tokens, thinking budget 4096 |
| Seeds | 1, 2, 3 (repeats of the same configuration; sampling differs between them) |
| Hardware | 4-minute runs: 1 × A100 40 GB, 16 CPUs. 50-call baseline, ontology and Exp. 2 evaluation: 1 × H100, H200, A100 80 GB, A100 40 GB (added 2026-11-30) or L40S, whichever is free first, with 4 CPUs and 48 GB. These were lowered from 8 CPUs and 64 GB while queued on 2026-11-30, because the H100/H200 nodes had idle GPUs but no free CPUs. Later that day the GPU list was broadened from H100/H200 only, because low fair-share priority kept the jobs waiting. Record each seed's GPU from the first line of its job log. Both: 4 tasks at a time |

## Exp. 1 results, 4-minute budget (2026-11-05)

These runs used a 50-tool-call limit plus a 4-minute limit per task, chosen to fit Kaggle's 12-hour scoring window. The time limit, not the call limit, ended most runs, so the 50-call rerun will replace these as the reference point for H1–H3. The archives are `reports/baseline_12b/baseline_12b_seed{1,2,3}.tar.gz`.

### Resolution and how runs ended

| Seed | Resolved | Rate | Ended normally | Time limit | Call limit | Errors | Mean tool calls | Empty patch | Called `submit_patch` |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 24/112 | 21.4% | 25 | 82 | 5 | 0 | 24.1 | 51 | 11 |
| 2 | 19/112 | 17.0% | 22 | 86 | 4 | 0 | 24.4 | 61 | 13 |
| 3 | 20/112 | 17.9% | 22 | 87 | 3 | 0 | 23.2 | 63 | 8 |
| **Mean** | **21.0** | **18.8%** | **23.0** | **85.0** | **4.0** | **0** | **23.9** | **58.3** | **10.7** |

- **Interval:** the 95% bootstrap interval over tasks is 12.5% to 25.6%. The seeds range from 17.0% to 21.4%.
- **Every resolved run ended normally:** no run that hit a limit was resolved, while 63 of the 69 runs that ended normally were. Mean run time was about 248 s.
- **Many runs produced no patch:** 52% of runs ended without changing any code.
- **Paper correction:** the draft says 87–90 runs per seed exhausted the "step budget." It was mostly the 4-minute time limit: 255 of the 267 limited runs hit time, and 12 hit the call limit.

### By repository (mean over seeds)

| Repository | Tasks | Rate |
|---|---|---|
| fastapi/fastapi | 61 | 20.2% |
| Textualize/rich | 45 | 15.6% |
| psf/requests | 5 | 33.3% |
| encode/httpx | 1 | 0.0% |

The requests and httpx subsets are too small for conclusions about those repositories on their own.

### Consistency across seeds

| Seeds passed | Tasks |
|---|---|
| 0 of 3 | 84 |
| 1 of 3 | 7 |
| 2 of 3 | 7 |
| 3 of 3 | 14 |

- **Seed-to-seed noise:** seed 1 vs seed 2, with nothing changed, differs by +4.5 points (paired 95% −0.9 to +9.8; better on 7 tasks, worse on 2; sign test p = 0.18). A new method needs to clearly exceed this.
- **Always solved (14 tasks):** fastapi_14301, fastapi_14303, fastapi_14361, fastapi_14372, fastapi_14458, fastapi_14492, fastapi_14786, fastapi_9425, requests_7315, rich_3006, rich_3067, rich_3454, rich_3518, rich_3905.
- **Mixed results (14 tasks):** fastapi_13537, fastapi_14297, fastapi_14356, fastapi_14360, fastapi_14459, fastapi_14794, fastapi_5077, fastapi_9555, fastapi_9753, requests_7205, requests_7309, rich_2725, rich_2943, rich_3882. These are the only tasks whose GRPO groups would contain both successes and failures for the frozen model, which supports training on SWE-Gym and keeping the 112 for evaluation.

### Code localization

Localization is measured at the file level against the non-test files the reference patch changes. The agent's ranking is the order in which it first read or changed each file (`read_file`, `edit_file`, `write_file`). Recall@k is the fraction of reference files among its first k files.

| Metric | All runs | Resolved runs | Unresolved runs |
|---|---|---|---|
| Recall@1 | 47.9% | 79.9% | 40.5% |
| Recall@3 | 66.2% | 94.7% | 59.6% |
| Recall@5 | 73.0% | 96.8% | 67.5% |
| Recall@10 | 77.0% | 98.4% | 72.0% |

- **Changed files vs the reference:** of the files the reference patch changes, the agent's patch touches 31.1% (recall). Of the files the agent changes, 69.7% are reference files (precision). Recall counts empty patches as 0, and precision counts only runs with a patch.
- **Localization isn't the main failure:** unresolved runs still reach the right file within 3 files 60% of the time. Most failures happen after the agent has found the file, as runs that don't finish or don't produce a patch. This is the gap a state representation that tracks progress (f_dynamic, f_history) is meant to close.

### Tool use (mean calls per run, 336 runs)

| Tool | Calls per run |
|---|---|
| `read_file` | 12.86 |
| `run_command` | 9.33 |
| `edit_file` | 1.32 |
| `write_file` | 0.36 |
| `search_similar_code` | 0.12 |
| `submit_patch` | 0.10 |
| `get_code_neighbors` | 0.04 |
| `get_status` | 0.01 |
| `get_code_subgraph` | 0.00 |

- **The graph tools go almost unused:** only 35 of 336 runs used any of them, and `get_code_subgraph` was never called. The frozen model rarely uses the repository graph on its own, which motivates putting the graph into the state (f_structural) instead of leaving it behind tools.
- **Malformed tool calls happen:** some calls had broken argument names, such as `start_line"`. That supports the SFT warm start for tool syntax.
- **Tokens:** mean 234,758 prompt tokens and 9,152 completion tokens per run. vLLM's prefix cache hit rate was about 79% in the smoke test.

## Exp. 1, 50-call budget (done 2026-12-02)

- **Smoke test (2026-11-28, job 7379920):** one task (`fastapi_15661`) on an A100.
  - vLLM started and ran at about 78 tokens/s. The agent made 41 tool calls in 367 s and submitted a patch.
  - It wasn't resolved: the agent wrote `scripts/release.py` instead of the `scripts/prepare_release.py` that the tests import.
  - No harness errors.
- **Full run:** `baseline_12b_calls50_seed{1,2,3}`, job 7418352, submitted 2026-11-29 on H100/H200, broadened on 2026-11-30 to also accept A100 80 GB and L40S. Runs end at 50 tool calls, with 15 minutes only as a safety net. No speculative decoding. A first submission on A100s (job 7417306) waited behind other jobs for all 8 A100s and was cancelled before it started.
- **Seed 1 (2026-11-30, job 7418352_1):** H100 80 GB, 4h17m. **25/112 resolved (22.3%)**, 95% bootstrap interval 15.2–30.4%. By repo: fastapi 24.6% (61), rich 17.8% (45), requests 40.0% (5), httpx 0% (1).

| How runs ended | Runs | Resolved | Median tool calls |
|---|---|---|---|
| Finished (submitted) | 53 | 25 | 44 |
| 50-call limit | 25 | 0 | 50 |
| 15-minute limit | 19 | 0 | 34 |
| Context window full (vLLM error) | 14 | 0 | 14 |
| Ended without `submit_patch` | 1 | 0 | 13 |

  - Recall@1/3/5/10: 46.5/62.0/70.1/75.9%. Edit recall 47.6%, precision 66.8%. Graph tools in 11 of 112 runs. 32 empty patches. Median run 7.7 minutes, longest 20 minutes.
  - **Context overflow:** vLLM served 32,768 tokens and every request reserved 8,192 for output, so prompts over about 24,500 tokens were rejected. Compaction every 15 calls didn't keep up when the agent read large files.
  - **The time limit wasn't just a safety net:** 17% of runs hit 15 minutes, even on an H100.
  - **Not comparable with later runs:** the limits were raised afterwards (65,536 tokens, 30 minutes). Seed 1 has to be rerun with the new limits. Its old results were renamed on PACE to `results/baseline_ctx32k_15min_seed1`, so the rerun can use the normal name and the `baseline_12b_calls50_seed*` pattern only picks up runs under the new limits.

### Results under 65k context and 30 minutes (Steven, 2026-12-02, branch `exp5-combined`)

**Runs:** `baseline_12b_calls50_seed{1,2,3}` (`agents/gemma_baseline`): frozen Gemma 4 12B, raw state with compaction, 50 calls, 30 minutes, 65,536-token context, 4 tasks at a time, first free GPU of `HX00|A100-80GB|A100-40GB|L40S` on `ice-gpu,coc-gpu`. These are the same settings as the Exp. 3, 4 and 5 runs, so this is the reference point for all of them. Every seed completed all 112 tasks; seeds that reached the 8-hour job limit were finished by a resume job that ran only the remaining tasks. All parts ran commit `08e6bbc`; `run.json` marks them "dirty" only because of the untracked SWE-Gym task list `tasks/swegym_valid.json`, which evaluation doesn't read. Archives: `reports/baseline_12b_calls50/` (results, traces, patches, logs).

| Seed | Resolved | Ended at a budget | Other ending | Mean tool calls |
|---|---|---|---|---|
| 1 | 31/112 (27.7%) | 43 | 0 | 40.5 |
| 2 | 27/112 (24.1%) | 53 | 1 | 40.3 |
| 3 | 29/112 (25.9%) | 51 | 1 | 40.2 |
| **Mean per-task pass rate** | **25.9%** (95% bootstrap CI 19.3–33.0%) | 49 per seed | | 40.3 |

- **How runs ended (336 runs):** 187 submitted a patch, 147 hit a budget (50 calls or 30 minutes), 2 ended otherwise ("other" is `summarize.py`'s error column; in earlier runs it was the agent stopping without `submit_patch`).
- **By repository:** fastapi 27.3% (61 tasks), rich 20.7% (45), requests 60.0% (5), httpx 0% (1).
- **Budget sensitivity:** 18.8% with the 4-minute limit, 22.3% for the single seed under 32k/15 minutes, 25.9% here.
- **To add:** the split of budget endings into the 50-call and 30-minute limits, and each seed's GPU.

## H1 variant: ontological state on frozen Gemma (frozen runs done)

This is an inference-only test of H1: the same frozen model, system prompt, tools, budgets, sampling and hardware as the 50-call Exp. 1. Only the state the model sees changes. It is compared with the 50-call Exp. 1, not Exp. 2, and does not test H2 or H3.

**How the state is built** (`agents/ontology/`, `scripts/ontology_state.py`, version 2 since 2026-11-30):
- **Recording:** an ADK plugin records every tool call and its result during the task.
- **What the model receives:** before each model call, the raw transcript is replaced by:
  1. the original task prompt
  2. one `<agent_state>` block, appended to the prompt's user turn
  3. the last 6 raw turns, starting at a model turn so every tool call keeps its result
- **The `<agent_state>` fields:** the model sees each field under a descriptive tag, because the paper's names mean nothing to a frozen model, and the block opens with one line saying what each section holds. The flat ablation has neither.

| Field | Tag the model sees | Contents |
|---|---|---|
| `f_task` | `<task>` | Issue title, identifiers (backticked names, CamelCase, snake_case) and `.py` paths it mentions |
| `f_semantic` | `<code_viewed>` | The code the agent has viewed (`read_file` and `cat`/`sed` output), newest first, with its own edits applied, and flagged when an edit elsewhere may have shifted line numbers; its last 3 searches with their output; files that appeared in search output but weren't opened |
| `f_structural` | `<related_code>` | From the task's code graph: entities named in the issue, and for the 3 most recently touched modules, the top-level entities they define and their call links to other non-test modules (top 8) |
| `f_dynamic` | `<changes_and_tests>` | Files changed, each successful edit as a diff hunk (newest first), the first lines of new files (which end up in the patch), failed edits with the last error, the last test run (pytest, unittest, tox or a `test*.py` script) with the last 20 lines of output, the last other command, and whether a patch was submitted |
| `f_history` | `<actions_so_far>` | Tool calls used out of 50, actions repeated 3 or more times, and every action as `tool target -> ok/ERROR` (oldest dropped first) |

- **Size limit:** each field has its own share of a 10,000-token budget (about 3.5 characters per token): `f_task` 6%, `f_structural` 10%, `f_dynamic` 24%, `f_history` 12%, and `f_semantic` the rest. Newest items win within a field, and the tool-call count, edit summary, last test run and submission status are always shown. Each request is counted with Gemma's own tokenizer and kept under vLLM's context less the output tokens and a 512-token margin (56,832 tokens with the 65,536-token context; `run_eval.py` derives it from `--max-model-len`, so state and raw-state agents get the same room): the state shrinks first, and the oldest of the recent raw turns are dropped if that isn't enough (the latest turn is always kept). Character estimates weren't enough: on the seed-1 replay, real tokenization was a median of 3.6 characters per token but as low as 1.3 for `rich` terminal output, which, under the old 32,768-token context, would have put 14 of 2,741 requests over the limit and 9 over the full context. Each call's log records the counted request size and how many raw turns were kept.
- **Flat ablation** (`agents/ontology_flat/`): exactly the same items, chosen the same way, as plain text in the order they happened, without the five fields. Comparing it with `agents/ontology/` separates better structure from different information, as the proposal's grader suggested.
- **No compaction:** `run_eval.py` turns off context compaction for both state agents, because the plugin replaces the transcript and compaction would only add summarizing model calls. The raw-state agents keep it. The report should mention this difference.
- **Logging:** every state sent to the model is written to `<run>/part-*/ontology/<task>.jsonl`, with the state version, format and token estimates. `run.json` records the agent's `state.yaml`.
- **A graph caveat:** the benchmark's graphs store each `calls` edge in both directions, so the structural field reports call links without a direction.
- **Why the system prompt is unchanged:** so the comparison isolates the state representation. The state block explains itself in one line.

**Version 1 vs 2.** Version 1 kept only file names and line ranges in `f_semantic` and the number of edits per file in `f_dynamic`, so code read more than 3 tool calls earlier was gone; on the 112 seed-1 runs its state averaged about 1,600 characters, while the agent averaged 13 file reads per task. It also cut the whole state at 9,000 characters, and missed `f_structural` for `requests` and `httpx`, whose `src/` layout didn't match the graph's module names. Version 2 fixes all of these. **Jobs 7420536 and 7420537 were submitted with version 1,** so their results must be reported as version 1, or rerun with version 2. A run's version is in its `run.json` (`state.version`, missing in version 1).

**Local checks:**
- 2026-11-30, version 1: replaying baseline runs of `rich_3278` (5 tool calls) and `rich_3521` (19 tool calls) through the plugin gave a state of about 1.4k and 2.8k characters. The request shrank from 11 and 39 turns to 7. The turns alternate user and model, and each request ends on a user turn.
- 2026-11-30, version 2 (`tests/test_ontology_state.py`): over all 2,741 model calls of the 112 seed-1 runs, the state was a median of 6,214 tokens (maximum 10,000), and the estimated request a median of 14,260 (maximum 23,977, under the 24,000 limit the 32,768-token context allowed at the time). The state shrank to fit on 23 calls. Both formats contain identical items. For all 129 tasks, the initial state contains no added line from the reference patch or test patch. Token counts are estimates; Gemma's tokenizer wasn't used.

**Version 1 jobs (Dylan, 2026-11-30):** `ontology_12b_calls50_seed{1,2,3}`, using **version 1** of the state (jobs 7420536 and 7420537, on hold). These aren't the runs reported below.

### Version 2 results (Ronald, 2026-12-01, branch `exp3-ontology-state`)

**Runs:** `ontology_v2_12b_calls50_seed{1,2,3}` (`agents/ontology`) and `ontology_flat_v2_12b_calls50_seed{1,2,3}` (`agents/ontology_flat`): frozen Gemma 4 12B, 50 calls, 30 minutes, 65,536-token context, 4 tasks at a time. A 2-task smoke test (`rich_2725`, `rich_4079`, the largest requests) passed first and gated the seeds automatically (`scripts/check_smoke.py`). **Every seed ran on an L40S** (`coc-gpu`). Seeds that reached the 8-hour job limit were finished by a resume job that ran only the remaining tasks. Archives: `reports/exp3_frozen/` (results, traces, patches, logs); the per-call state logs are kept separately (12–16 MB per seed, not in the repo).

All 6 seeds completed all 112 tasks (2026-12-02).

| Seed | Ontology | Flat |
|---|---|---|
| 1 | 36/112 (32.1%) | 30/112 (26.8%) |
| 2 | 33/112 (29.5%) | 31/112 (27.7%) |
| 3 | 31/112 (27.7%) | 39/112 (34.8%) |
| **Mean per-task pass rate** | **29.8%** (95% bootstrap CI 22.3–37.5%) | **29.8%** (22.9–36.9%) |

**Paired comparisons** (per-task mean pass rate over seeds, paired bootstrap over the 112 tasks, 10,000 samples):

| Comparison | Difference | 95% CI | Tasks better / worse |
|---|---|---|---|
| Ontology vs flat (representation) | +0.0 points | −3.9 to +4.2 | 13 / 15 |
| Ontology vs Exp. 1, 4-minute budget | +11.0 | +6.0 to +16.7 | 26 / 6 |
| Flat vs Exp. 1, 4-minute budget | +11.0 | +5.4 to +16.7 | 30 / 9 |

| How runs ended | Ontology (336 runs) | Flat (336 runs) |
|---|---|---|
| Finished (submitted) | 230 | 240 |
| 50-call limit | 50 | 52 |
| 30-minute limit | 50 | 42 |
| Stopped without `submit_patch` | 6 | 2 |

- **By repository:** fastapi 28.4% (ontology) vs 29.0% (flat), 61 tasks; rich 28.9% vs 28.9%, 45 tasks; requests 60.0% vs 53.3%, 5 tasks; httpx 0% for both.
- **Consistency across seeds** (tasks passed in 0/1/2/3 seeds): ontology 68/11/10/23; flat 62/16/18/16.
- **Representation doesn't matter here:** with identical information, the five labelled sections resolve exactly as often as the same items as plain text, with a tight interval. Any effect of the state comes from its information, not its organisation. This answers the proposal grader's question.
- **The comparison with the 4-minute Exp. 1 is confounded** by its far tighter limits. Against the raw baseline under the same limits (`baseline_12b_calls50`, 25.9%), ontology and flat are both +3.9 points, with paired intervals that include 0; see [paired comparisons](#paired-comparisons-of-the-frozen-conditions-2026-12-02). Dylan's earlier 50-call raw seed scored 22.3% under the older 32k/15-minute limits, on an H100.
- **Time-limit caveat:** 42–50 runs per condition hit 30 minutes, none resolved; the L40S is slower than the H100/H200 the baseline may get. It affects both conditions about equally, so it doesn't change ontology vs flat.
- **No harness errors:** "Stopped without `submit_patch`" is the agent ending its turn, as in the baseline. Ontology and flat seed 1 shared a node and, before the port fix, a vLLM port; flat seed 1 shows no connection errors.

**Analysis:**

```bash
python scripts/analyze_runs.py \
  --condition exp1=results/baseline_12b_calls50_seed* \
  --condition ontology=results/ontology_12b_calls50_seed* \
  --compare ontology:exp1
```

## Exp. 2: raw-state fine-tuning (partial results, 2026-12-04)

The method follows the 2026-11-30 decisions: rejection-sampling fine-tuning on SWE-Gym tasks, Gemma 4 12B, LoRA, with GRPO steps only if time allows.

| Stage | What | Status |
|---|---|---|
| A. Training tasks | Convert a SWE-Gym subset to the harness format (`scripts/prepare_swegym.py`), build per-task packages (`scripts/build_task_envs.py`), then keep tasks whose reference patch passes and empty patch fails | Done: 236 valid tasks (moto 200, conan 36) in `tasks/swegym_valid.json` on PACE |
| B. Trajectories | Run the frozen raw-state agent (Exp. 1 setup) several times per valid training task, and keep resolved runs as SFT examples, converted from the run traces to chat format with tool calls | Done: 472 runs (2 samples × 236 tasks), 126 resolved (26.7%); 122 kept over 75 tasks |
| C. LoRA SFT | Train a LoRA adapter for Gemma 4 12B on the kept runs | Done (job 7485571): 297 examples, stopped by the time limit after 0.85 epochs |
| D. Evaluation | Serve the adapter with vLLM through `run_eval.py` and run 3 seeds × 112 tasks with the Exp. 1 settings | Partial (job 7420743): seeds 1–2, 68 and 69 tasks before the 8-hour job limit |

### Stage A: SWE-Gym subset

- **Source:** SWE-Gym (Hugging Face `SWE-Gym/SWE-Gym`): 2,438 Python tasks from 11 repositories, created 2018-09 to 2024-05. None of them come from the 4 evaluation repositories, so there's no overlap with the 112.
- **Repositories kept:** the sandbox runs Python 3.13 and installs each repository offline, so only pure-Python repositories are used.

| Repository | SWE-Gym tasks | Sampled | Notes |
|---|---|---|---|
| getmoto/moto | 343 | 300 (capped at the number eligible) | Pilot: 1 of 2 reference patches passed; the other failed from botocore version drift |
| conan-io/conan | 75 | 70 | Pilot: 2 of 2 passed, once its server test requirements (PyJWT) were installed |
| iterative/dvc | 225 | 40 | Pilot: 0 of 1 passed; newer `dvc-objects` removed a module the old tests import |
| python/mypy | 257 | 0 | Its tests are `.test` data files, which the harness's pytest command can't select |
| pydantic/pydantic | 83 | 0 | Needs exact `pydantic-core` versions with no Python 3.13 wheels |
| facebookresearch/hydra | 66 | 0 | Generates its parser with ANTLR (Java) at install time |
| pandas, modin, MONAI, dask, bokeh | 1,389 | 0 | Compiled or very heavy dependencies |

**Full validation (2026-11-30, PACE jobs 7420298 and 7420299): 236 valid training tasks.**

| Repository | Sampled | Environments built | Valid (reference passes, empty fails) |
|---|---|---|---|
| getmoto/moto | 300 | 300 | 200 |
| conan-io/conan | 68 (all eligible) | 68 | 36 |
| iterative/dvc | 40 | 38 | 0 |
| **Total** | **408** | **406** | **236** |

- **Environments:** 353 needed relaxed pins, 52 needed no version limits, and 1 used the task's date. 2 failed.
- **Most common reasons reference patches failed:**
  - missing `semver` (29) and `mockssh` (10), test requirements not in the files read
  - missing `docker` (14)
  - `funcy.py3` removed in newer funcy (10)
  - assertion changes from newer libraries
- **Why the losses are acceptable:** these drop tasks rather than corrupt them. 236 tasks is enough for stage B.
- **dvc yielded nothing.** It could be dropped from future runs.

**Pilot validation (2026-11-30, local Docker sandbox):** one or two tasks per repository, graded with the reference patch and an empty patch. Empty patches failed on every task, so no task passes without a fix. Version drift is the main loss: SWE-Gym tasks are older than the newest Python 3.13 wheels, so many packages resolve to newer versions than the task used. Those tasks are simply dropped by validation. The exact valid count will come from the full run below.

- **Filters:** a task is eligible if its reference patch changes 1–3 files and it has a test patch and FAIL_TO_PASS tests. Sampling uses seed 0.
- **Snapshots:** the repository at the base commit, in a fresh one-commit git repository, so no later history is visible. Each is about 2.5–6 MB.
- **Package environments:** the same date-cutoff build as the evaluation tasks, with these differences for the SWE-Gym repositories only:
  - It also reads `setup.cfg`/`setup.py` requirements, pyproject test extras and conan's dev/server requirement files.
  - It skips more development-only tools.
  - It builds pure-Python packages that publish only source. Known compiled packages must still come as prebuilt wheels so they match the sandbox's Linux Python 3.13.
  - It has a last attempt with no version limits.
  
  The 112 evaluation tasks' requirement lists are unchanged, which I checked against the original script.
- **Jobs (2026-11-30):** conversion and environment builds as job 7420298 (`slurm/prepare_swegym.sbatch`), then validation as job 7420299 (`slurm/validate_swegym.sbatch`). Validation writes the valid list to `tasks/swegym_valid.json`.

### Stage B: trajectory collection and SFT data

- **Collection agent** (`agents/collect_raw/`): the Exp. 1 agent with the same raw state, system prompt, tools and budgets (50 calls, 30 minutes, 65,536-token context). Only the temperature changes, from 0.2 to 0.8, so repeated samples differ and more tasks get at least one success.
- **Collection runs** (`slurm/collect_swegym.sbatch`, job 7443774, submitted 2026-11-30 and replacing 7420538): 2 samples (seeds 1–2) per valid SWE-Gym task. Each sample is split into two halves of 118 tasks (alternating, so both halves mix repositories), because 236 tasks at 4 at a time would take about 9 hours, over PACE's 8-hour limit. That makes 4 jobs, `collect_raw_seed{1,2}{a,b}`, at most 2 at once, with 4 CPUs and 48 GB. Collection isn't a compared run, so it takes any GPU that can serve the model in bf16: H100, H200, A100 80 or 40 GB, L40S or A40 (broadened 2026-11-30 to shorten the wait). A slower GPU means fewer runs finish within 30 minutes, which only lowers the yield of training examples; it doesn't bias evaluation. More samples can be added later if too few tasks get a success.
- **SFT conversion** (`scripts/build_sft_data.py`): keeps only resolved runs and rebuilds each run's conversation from its trace, in the OpenAI chat format:
  - `system`: the agent's system prompt
  - `user`: the harness's task prompt
  - `assistant`: one per model turn, with the thought kept separate as `reasoning`, plus text and tool calls
  - `tool`: each tool's JSON result, as the model saw it
  
  The tool schemas are saved to `tools.json`, exactly as LiteLLM sends them to vLLM.
- **Filters:**
  - drop runs with malformed tool calls (unknown tools or argument names), so the adapter doesn't learn them
  - no length cap: long runs are split into windows at training time (stage C)
  - keep at most 2 runs per task, fewest tool calls first, so easy tasks don't dominate
  - refuse any evaluation task id
- **Format test (2026-11-30):** I ran the converter on the 4-minute baseline runs as a format check only, never as training data. Of 63 resolved runs, it kept 33 examples from 24 tasks, averaging 19 assistant turns and 77k characters. 25 were dropped as too long. Stage C may need a longer limit, or truncation instead of dropping.
- **A known mismatch:** SWE-Gym tasks have no code graphs, so the harness leaves the "Code Intelligence Tools" section out of their task prompt and graph tool calls return errors. The evaluation tasks have graphs. This is a small difference between training and evaluation inputs.

### Stage C: LoRA SFT

**Base model:** the full-precision `google/gemma-4/transformers/gemma-4-12b-it` (version 2, 23.9 GB), downloaded to `models/gemma-4-12b-it`. The served QAT checkpoint is stored packed in 4 bits, so it can't be trained directly. Kaggle's `gemma-4-12b-it-qat-q4_0-unquantized` was considered, but its single 3.1 GB file is too small to be full-precision 12B weights. The adapter is trained on bf16 weights and served on the QAT weights; the paper should state that mismatch.

**Training** (`scripts/train_sft.py`, `slurm/train_sft.sbatch`): one job does all of stage C.
1. **Build and check the data.** It builds the SFT data from the collection runs and renders each example with Gemma 4's own chat template, with the harness's tool schemas and thinking on, as at evaluation.
2. **Choose the loss tokens.** Gemma's template renders the whole tool loop as one model turn, with each tool result embedded after its call. Loss covers only what the model generates:
   - each `<|channel>thought…<channel|>` block
   - each `<|tool_call>…<tool_call|>`, in Gemma's native argument format, plus the `<|tool_response>` marker that ends the model's output
   - a final answer, if the run ends with one
   
   The system prompt, task prompt, tool results and narration text are context only. Narration counts as context because the template moves it after the tool result, away from where the model wrote it.
3. **Split long runs into windows** (added 2026-12-01). The harness compacts the agent's history every 15 tool calls, so the model never saw a long run all at once, but the rebuilt transcript is the whole run. On seed 1 of collection, only 23 of 101 usable successful runs fit the old 110k-character cap (median 216k characters). Now any run longer than 32,768 tokens becomes several examples:
   - each window is the system prompt, the task prompt and consecutive steps (an assistant turn plus its tool results), up to 32,768 tokens
   - each later window starts with the previous window's last 2 steps as context only, so every step is a target exactly once
   - a window is dropped if a single step is too long on its own, or if the rendered spans don't match the expected count (a safety check against masking the wrong tokens)
   - held-out tasks are still chosen by task, so all windows of a run stay on the same side
4. **Stop early if needed.** It stops if fewer than 50 examples are usable, or if any of the first 3 losses isn't finite. The first epoch starts with the longest example, so an out-of-memory error shows up in these first steps. A separate short job, `slurm/smoke_train.sbatch`, runs 4 steps and the serving check on a copy of the agent, and `scripts/check_model_wiring.py` checks on CPU that the LoRA targets match real layers.
5. **Train.** LoRA settings:
   - rank 16, alpha 32, dropout 0.05
   - applied to q/k/v/o/gate/up/down projections in the language model only
   - AdamW at 1e-4, with 10% warmup then cosine decay
   - effective batch of 8 examples through gradient accumulation; gradient clipping at 1.0
   - bf16 with gradient checkpointing
   - epochs chosen from the data size: 3 below 150 examples, 2 below 400, else 1
   - 10% of tasks held out for a held-out loss each epoch
   
   Logits are computed only at target positions, since a full 32k-token sequence over the 262k vocabulary would need tens of GB, in chunks of 1,024 that are recomputed during the backward pass (kept, they would cost about 5 GB per chunk). Gemma's final-logit softcap (30.0) is applied.
6. **Save** a PEFT adapter to `agents/raw_state_sft/adapters/raw_sft/`, saving early if the job nears its time limit.
7. **Check serving.** vLLM must load the adapter on the QAT checkpoint and complete one SWE-Gym task.

**Local check (2026-11-30):** I rendered the 33 format-test examples with the real tokenizer and template; no training ran. 32 were usable, with a median of 24k tokens and a maximum of 31.8k. 37% of tokens are targets, and the target runs start and end where intended: thought → call → `<|tool_response>`, with the tool output left as context.

### Stage D: evaluation

- **Agent:** `agents/raw_state_sft/` is the Exp. 1 agent plus `adapter: raw_sft`.
- **Missing-adapter guard:** `run_eval.py` now refuses to run an agent whose declared adapter is missing. Otherwise the harness would quietly serve the base model and the Exp. 2 numbers would really be Exp. 1's.
- **Runs:** `raw_sft_12b_calls50_seed{1,2,3}`, with the Exp. 1 settings: 50 calls, 30 minutes, 65,536-token context, the same GPU list (H100, H200, A100 80 GB, A100 40 GB or L40S), 4 tasks at a time, temperature 0.2.

**Jobs (2026-11-30):**
- **Download** of the bf16 weights: job 7420741 (CPU).
- **Training:** job 7420742, on any H100, H200 or A100 80 GB (broadened 2026-11-30; L40S and A40 have too little memory for bf16 12B training). The GPU changes speed, not the result beyond bf16 rounding. On an A100, training is expected to take about 2–3 times longer, still well inside the 400-minute limit; the log records whether every planned epoch finished. It starts after all collection jobs (7443774) have ended, whether or not each finished in time. A half that runs out of time still leaves its finished runs, and training stops itself if fewer than 50 examples are usable.
- **Evaluation:** job 7420743, at most 2 seeds at once, after training succeeds.

### Results (partial, 2026-12-04)

**Collection (job 7443774, 2026-12-01):** 472 runs on coc-gpu L40S cards. 126 resolved (26.7%): seed 1 36 + 31, seed 2 33 + 26 over the two halves. No context-window failures; about 10% hit the 30-minute limit. The converter kept 122 resolved runs from 75 tasks (moto 98, conan 24) and dropped 4 with malformed tool calls; none were over the per-task cap. Resolved runs average 41 assistant turns and 195k characters.

**SFT data:** 297 examples, 29 whole runs and 93 split into windows (at most 5 per run), none dropped. 272 for training and 25 held out (by task), median 28,754 tokens, maximum 32,703, 2.12M target tokens.

**Training (job 7485571, 2026-12-03, one A100 80 GB on coc-gpu):**
- LoRA with 65.6M trainable parameters (0.55%), peak memory 57.8 GiB.
- 2 epochs (68 optimizer steps) were planned, but each example took about 100 seconds, so the 400-minute limit stopped training after 231 examples: **0.85 epochs, 28 optimizer steps**. The adapter was saved at that point.
- Training loss fell from about 0.32 to 0.16. Held-out loss after the partial epoch: 0.218.
- The serving check passed: vLLM loaded the adapter on the QAT checkpoint and the agent made 50 tool calls on one SWE-Gym task.
- A first training job (7420742, 2026-12-02) trained nothing: it was submitted before the windowing change, Slurm ran its saved copy of the old script, and the old length cap left only 30 examples.
- A smoke test (job 7490684, H200) ran 4 steps and the serving check first; it passed with 57.9 GiB peak memory.

**Evaluation (job 7420743, 2026-12-03):** `raw_sft_12b_calls50_seed{1,2}` with the shared settings (50 calls, 30 minutes, 65,536-token context, 4 tasks at a time), both on L40S. Each seed hit the 8-hour job limit before finishing; seed 3 was cancelled. Archives: `reports/exp2_partial/` (without the adapter, which stays on PACE).

| Seed | Tasks run | Resolved | Submitted | 30-minute limit | 50-call limit | Other | Mean calls |
|---|---|---|---|---|---|---|---|
| 1 | 68 | 13 (19.1%) | 16 | 49 | 2 | 1 | 28.3 |
| 2 | 69 | 12 (17.4%) | 19 | 46 | 4 | 0 | 29.7 |

**Paired against frozen raw (Exp. 1, 3 seeds, same limits)** with `scripts/analyze_runs.py`, on the 69 tasks Exp. 2 ran (per-task mean over the seeds that ran it):

| Comparison | Tasks | Exp. 2 | Exp. 1 on the same tasks | Difference | Paired 95% CI | Better / worse | Sign test p |
|---|---|---|---|---|---|---|---|
| Exp. 2 vs raw | 69 | 18.8% | 28.0% | **−9.2** | **−16.2 to −2.9** | 5 / 16 | **0.027** |

| Metric (all runs) | Exp. 2 (137 runs) | Exp. 1 (336 runs) |
|---|---|---|
| Recall@1 / @5 / @10 | 35.6 / 57.7 / 60.9% | 49.4 / 74.5 / 78.4% |
| Edit recall / precision | 31.5 / 79.5% | 51.6 / 66.1% |
| Empty patches | 76 (55%) | 80 (24%) |
| Called `submit_patch` | 20 | 149 |
| Mean completion tokens per run | 59.5k | 30.8k |

- **Exp. 2 is worse than frozen raw**, and this is the one Exp. 2 result whose interval excludes 0. It comes mostly from runs ending at the 30-minute limit before submitting a patch, not from worse patches: edit precision is higher, but over half the runs leave an empty patch.

- **The adapter made the model verbose.** It now writes long visible reasoning before each call: a median of 3,369 generated tokens per call against 111 for the frozen model during collection, so each call took about 64 seconds on an L40S. 67–72% of runs hit the 30-minute limit, against 16% (55 of 336) for frozen raw, and runs made fewer calls (28–30 against 40.3).
- **Likely cause:** windowing gives long successful runs several examples each, and those runs contain the most reasoning text; the adapter also saw less than one epoch. This is an inference, not a tested explanation.
- **Caveats:** partial task coverage (the tasks run first are not a random sample of the 112); 2 seeds instead of 3; the adapter is undertrained and was trained on bf16 weights but served on the 4-bit QAT checkpoint; both seeds ran on L40S, where the 30-minute limit binds more than on faster GPUs. The trained variants of Exps. 3–5 were not run.
- **A rerun was queued but did not finish before the deadline:** `raw_sft_fast_seed{1,2}` (jobs 7513077 and 7513078) on H100/H200/A100 only, 8 tasks at a time and a 60-minute limit. Those settings differ from the other conditions, so they would be reported as a sensitivity check, not as the main Exp. 2 result.

## Exp. 4: learned fusion (frozen runs done)

**Method:**
- **Encoder:** a cross-attention fusion encoder `E_φ` (`learned_fusion/`, about 3M parameters).
  - **Queries:** the agent's state at each model call: issue chunks, code it viewed or edited, its last 8 actions, and the latest tool output. Each is a mean-pooled Gemma 4 token embedding plus a learned type embedding.
  - **Keys and values:** candidate code entities from the task's repository (module headers, functions, classes, methods; parsed with `ast`, linked by calls and class membership). Each carries learned flags: in a file the agent opened, a graph neighbour of viewed code, named in the issue, or shown before.
  - **Scoring:** `ContextSelector` scores each candidate from its value vector and the mean attended context.
- **What Gemma receives:** the top 5 entities go into the latest tool result as a `<repository_context>` block of at most about 2,000 tokens. The raw transcript, compaction, prompt, tools, budgets and sampling are those of the raw-state agent.
- **Why selection instead of soft prompts:** vLLM 0.19 accepts prompt embeddings only for a whole prompt on its completions endpoint, without prefix caching, while the agent uses chat completions with tool calls.

**Training (Gemma frozen):**
1. **Warm start:** a multi-positive softmax loss over the candidate pool. The positives are the entities each SWE-Gym reference patch changes, at the first call and at states replayed from Exp. 2's collection runs.
2. **Optional GRPO:** G = 4 runs per task with Gumbel-sampled top-k selections. The advantage is the group-normalized 0/1 resolution reward, and the policy is the Plackett-Luce probability of each call's ordered selection. The loss is a clipped surrogate (ε = 0.2) with a small L2 pull toward the warm start.

The 112 evaluation tasks are never used for training; the scripts refuse them.

**Conditions:** `fusion` (frozen Gemma) vs Exp. 1, and `fusion_sft` (Exp. 2's adapter) vs Exp. 2 for H2. Each is 3 seeds × 112 tasks with the Exp. 1 settings.

**Offline result to report:** held-out localization recall@k on SWE-Gym, learned scores vs cosine retrieval, from `results/train_fusion/warmstart_summary.json`.

**Results (frozen, 65k context and 30 minutes, Steven, 2026-12-02, branch `exp5-combined`):** `fusion_v2_12b_calls50_seed{1,2,3}` (`agents/fusion`, warm-started encoder `results/train_fusion/selector.pt`), with the same settings, GPU list and commit (`08e6bbc`) as the 50-call Exp. 1. Every seed completed all 112 tasks. Archives: `reports/exp4_frozen/`; the per-call encoder logs (`part-*/fusion/`) and the copied encoder weights stay on PACE (the encoder's SHA-256 is in each part's `run.json`).

| Seed | Resolved | Ended at a budget | Other ending | Mean tool calls |
|---|---|---|---|---|
| 1 | 33/112 (29.5%) | 51 | 1 | 38.3 |
| 2 | 29/112 (25.9%) | 50 | 0 | 36.9 |
| 3 | 33/112 (29.5%) | 45 | 3 | 35.6 |
| **Mean per-task pass rate** | **28.3%** (95% bootstrap CI 20.8–35.7%) | 49 per seed | | 36.9 |

- **How runs ended (336 runs):** 186 submitted, 146 hit a budget, 4 ended otherwise.
- **By repository:** fastapi 26.2% (61 tasks), rich 23.0% (45), requests 100% (5), httpx 33.3% (1).
- **Earlier runs, not comparable:** `fusion_12b_calls50_seed{1,2,3}` under the old 32k context and 15 minutes resolved 29/112 in every seed (25.9%). Report them only as a side note.

**Offline result (warm start, 23 held-out SWE-Gym tasks, first-call states):** file recall@5 61.6% for the learned encoder vs 17.4% for cosine retrieval; entity recall@5 43.5% vs 0%.

## Exp. 5: combined state (frozen runs done)

**Method:** the H3 condition combines Exps. 3 and 4 as the proposal describes: the raw interaction is first projected into the ontology fields, and those fields are the fusion encoder's inputs.
- **State:** exactly Exp. 3's version-2 state (task prompt, `<agent_state>` with the five fields, the last 6 raw turns, no compaction), plus a sixth section, `<selected_code>`, holding the top 5 entities the encoder selects.
- **Encoder inputs:** each ontology field's items, embedded as in Exp. 4 and tagged with one learned type per field (`f_task`, `f_semantic`, `f_structural`, `f_dynamic`, `f_history`). `f_task` also includes the issue text in chunks.
- **Candidates and scoring:** the same code index, candidate pool, structural flags and `ContextSelector` as Exp. 4.
- **Request fitting:** the whole request is counted with Gemma's tokenizer under the limit derived from the 65,536-token context. The fields shrink first, then entities are dropped.
- **Training:** the same warm start (and optional GRPO) as Exp. 4, with states replayed into the ontology fields. It produces a separate encoder; Gemma stays frozen.
- **Conditions:** `combined` (frozen Gemma) vs `ontology` (Exp. 3) and `fusion` (Exp. 4) under the same limits, paired per task. `combined_sft` adds Exp. 2's adapter if time allows.

**Caveats:** the proposal's Exp. 5 trains LoRA with GRPO on the combined state; this version keeps Gemma frozen. The selection adds a section rather than replacing the fields. In training, SWE-Gym's `f_structural` comes from our code index, because SWE-Gym has no benchmark graphs.

**Results (frozen, 65k context and 30 minutes, Steven, 2026-12-02, branch `exp5-combined`):** `combined_12b_calls50_seed{1,2,3}` (`agents/combined`, warm-started encoder `results/train_combined/selector.pt`, job 7460034), with the same settings, GPU list and commit (`08e6bbc`) as the 50-call Exp. 1. A CPU preflight (job 7460736) passed first. Every seed completed all 112 tasks. Archives: `reports/exp5_frozen/`; the per-call state and encoder logs (`part-*/combined/`) and the copied encoder weights stay on PACE.

| Seed | Resolved | Ended at a budget | Other ending | Mean tool calls |
|---|---|---|---|---|
| 1 | 36/112 (32.1%) | 30 | 1 | 40.9 |
| 2 | 29/112 (25.9%) | 38 | 1 | 38.4 |
| 3 | 43/112 (38.4%) | 38 | 1 | 38.1 |
| **Mean per-task pass rate** | **32.1%** (95% bootstrap CI 25.0–39.6%) | 35 per seed | | 39.1 |

- **How runs ended (336 runs):** 227 submitted, 106 hit a budget, 3 ended otherwise.
- **By repository:** fastapi 32.8% (61 tasks), rich 25.9% (45), requests 80.0% (5), httpx 33.3% (1).
- **Seed spread:** 25.9% to 38.4%, the widest of any condition, so single seeds say little.
- **Memory event:** Slurm logged one out-of-memory kill in seed 3's first job (7460739; peak 50.3 GB against the 48 GB limit). Not yet examined whether it caused seed 3's one "other" ending.

## Paired comparisons of the frozen conditions (2026-12-02)

All five frozen conditions use the same limits: frozen Gemma 4 12B, 50 calls, 30 minutes, 65,536-token context, 4 tasks at a time, 3 seeds × 112 tasks. Each difference is the per-task mean pass rate over seeds, with a paired bootstrap 95% interval over the 112 tasks (10,000 samples) and an exact two-sided sign test over the tasks where the two conditions differ. Computed with `scripts/analyze_runs.py` from the archives in `reports/` (command in [Analysis method](#analysis-method)).

| Condition | Mean | 95% CI over tasks | Seeds | Submitted | 30-minute limit | 50-call limit | Mean calls | Recall@5 |
|---|---|---|---|---|---|---|---|---|
| Raw (Exp. 1) | 25.9% | 19.0–33.0% | 27.7 / 24.1 / 25.9% | 187 | 55 | 92 | 40.3 | 74.5% |
| Fusion (Exp. 4) | 28.3% | 21.1–35.7% | 29.5 / 25.9 / 29.5% | 186 | 78 | 64 | 36.9 | 72.5% |
| Ontology (Exp. 3) | 29.8% | 22.3–37.5% | 32.1 / 29.5 / 27.7% | 230 | 50 | 50 | 38.2 | 76.7% |
| Flat ablation (Exp. 3) | 29.8% | 22.9–36.9% | 26.8 / 27.7 / 34.8% | 240 | 42 | 52 | 37.0 | 75.4% |
| Combined (Exp. 5) | 32.1% | 25.0–39.6% | 32.1 / 25.9 / 38.4% | 227 | 54 | 52 | 39.1 | 78.2% |

| Comparison | Question | Difference | Paired 95% CI | Better / worse | Sign test p |
|---|---|---|---|---|---|
| Ontology vs raw | H1 (frozen) | +3.9 | −0.9 to +8.6 | 22 / 13 | 0.175 |
| Flat vs raw | Information | +3.9 | −0.6 to +8.3 | 23 / 15 | 0.256 |
| Ontology vs flat | Representation | +0.0 | −3.9 to +4.2 | 13 / 15 | 0.851 |
| Fusion vs raw | H2 (frozen) | +2.4 | −2.1 to +6.8 | 19 / 13 | 0.377 |
| Combined vs raw | | **+6.2** | **+2.4 to +10.4** | 27 / 11 | **0.014** |
| Combined vs ontology | H3 (frozen) | +2.4 | −1.8 to +6.5 | 19 / 13 | 0.377 |
| Combined vs fusion | H3 (frozen) | +3.9 | −0.3 to +8.0 | 20 / 9 | 0.061 |

- **Every structured state is ahead of raw**, by 2.4–6.2 points, but only the combined state's gain has an interval above 0. Under the rule in [Analysis method](#analysis-method), H1 and H2 are not supported on frozen Gemma: the gains point the right way but are within noise.
- **H3 is not supported:** combined is ahead of both ontology and fusion, but neither interval excludes 0 (combined vs fusion comes closest, p = 0.061).
- **Information, not representation:** flat matches ontology exactly, so the ontology's gain over raw comes from what the state holds (code viewed with edits applied, diff, history), not from its labelled sections.
- **The state agents submit more:** ontology, flat and combined submit 227–240 patches against 186–187 for raw and fusion, which keep the raw transcript. Raw hits the 50-call limit most (92 runs); fusion hits the 30-minute limit most (78).
- **Seeds:** spreads within a condition (up to 12.5 points for combined) are as large as the differences between conditions, which is why only the paired comparisons are interpreted.
- **Caveats:** the 30-minute limit binds in 42–78 runs per condition and depends on the GPU. Exp. 3 ran on L40S; the other conditions' GPUs are in their Slurm logs on PACE, not the archives. Multiple comparisons are not corrected for; with seven tests, p = 0.014 is suggestive rather than conclusive.

## PACE job plan (2026-11-30)

At most 3 GPU jobs run at once. Phases are chained with Slurm dependencies, and arrays are throttled.

| Phase | Jobs | GPUs at once | Starts when |
|---|---|---|---|
| Done | Exp. 1 seed 1 under the old limits (7418352_1); SWE-Gym conversion and validation (7420298, 7420299); bf16 download (7420741) | | |
| 1 | Exp. 2 collection, 2 seeds × 2 halves, at most 2 at once (7443774) | 2 | GPUs are free |
| 2 | LoRA training: build the SFT data, check, train, then a serving check, all in one job (7420742) | 1 | All collection jobs have ended |
| 3 | Exp. 2 evaluation, seeds 1–3, at most 2 at once (7420743) | 2 | Training succeeds |
| Held | Exp. 1 seeds 2–3 (7418352), ontology (7420536, 7420537). Seed 1 also needs a rerun under the new limits | up to 1 alongside phases 1–3 | Released by hand |

## Analysis method

```bash
python scripts/analyze_runs.py \
  --condition exp1='results/baseline_12b_calls50_seed*' \
  --condition exp3='results/ontology_v2_12b_calls50_seed*' \
  --condition flat='results/ontology_flat_v2_12b_calls50_seed*' \
  --condition exp4='results/fusion_v2_12b_calls50_seed*' \
  --condition exp5='results/combined_12b_calls50_seed*' \
  --compare exp3:exp1 --compare flat:exp1 --compare exp3:flat --compare exp4:exp1 \
  --compare exp5:exp1 --compare exp5:exp3 --compare exp5:exp4 \
  --json results/analysis.json
```

These are the frozen conditions, with the run names used in the `reports/` archives; extract the archives into `results/` first. The partial Exp. 2 comparison adds `--condition exp2='results/raw_sft_12b_calls50_seed*' --compare exp2:exp1` (archives in `reports/exp2_partial/`).

- **Resolution rate:** the mean over seeds, with a 95% bootstrap interval over tasks (each task's mean pass rate across seeds; 10,000 samples, fixed seed).
- **Paired comparisons:** H1–H3 compare conditions on the same tasks. For each task, the difference in mean pass rate between the two conditions, with:
  - a paired bootstrap 95% interval
  - an exact two-sided sign test over the tasks where the conditions differ
  
  With about 4 points of seed noise and an interval about 13 points wide, a gain should only be claimed if the paired interval excludes 0.
- **Secondary metrics:** tool calls per issue, how runs ended, the empty-patch rate, recall@{1,3,5,10}, edit recall and precision, and graph-tool use.
- **Keep fixed across compared conditions:** the GPU list (H100, H200, A100 80 GB, A100 40 GB or L40S, with each run's GPU recorded), 4 CPUs and 48 GB per job, concurrency (4), budgets (50 calls, 30 minutes), the 65,536-token context, sampling settings, and speculative decoding (off).

## Data still needed

1. ~~**Exp. 1 at the 50-call budget**~~: done 2026-12-02 (25.9%).
2. **SFT warm-start data:** successful multi-turn runs, not only reference diffs, so the model learns tool syntax. They must come from tasks outside the 112, such as SWE-Gym, to avoid training on the test set.
3. **SWE-Gym code graphs:** these have to be built for any SWE-Gym training tasks. Reuse the benchmark's AST pipeline.
4. **Exp. 2–5 evaluation runs:** frozen Exps. 3, 4 and 5 are done (archives in `reports/exp3_frozen/`, `reports/exp4_frozen/`, `reports/exp5_frozen/`). Exp. 2 is partial (68 and 69 tasks over 2 seeds, archives in `reports/exp2_partial/`). Not run: the trained variants (`fusion_sft`, `combined_sft`), which need Exp. 2's adapter.
5. ~~**Paired comparisons** of the frozen conditions~~: done 2026-12-02; see [paired comparisons](#paired-comparisons-of-the-frozen-conditions-2026-12-02).
