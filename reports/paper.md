# Experimental data for the paper

Data collected so far for *Learning Structured State Representations for Local Reinforcement Learning-Based Software Engineering Agents*, and the data still needed to test H1–H3. Numbers come from the archives in `reports/baseline_12b/` and from `scripts/analyze_runs.py`. Update this file as each experiment finishes.

Last updated: 2026-11-29.

## Status by hypothesis

| Item | Needs | Status |
|---|---|---|
| Exp. 1, frozen Gemma (reference point) | 3 seeds × 112 tasks, 50-call budget | Done with the 4-minute budget (below). The 50-call rerun, `baseline_12b_calls50_seed{1,2,3}`, was submitted as PACE job 7418352 on 2026-11-29 |
| Exp. 2, raw-state SFT + GRPO | Training pipeline, then 3 seeds × 112 tasks | Started on branch `exp2-raw-state`. Stage A (SWE-Gym training tasks) is queued on PACE; see [Exp. 2](#exp-2-raw-state-fine-tuning-in-progress-branch-exp2-raw-state) |
| H1, ontological > raw | Exp. 3 vs Exp. 2, paired per task | Trained Exp. 3 not started. The inference-only variant (`agents/ontology/`, frozen Gemma, compared with Exp. 1) is queued as jobs 7420536 and 7420537, after the baseline |
| H2, fusion > raw | Exp. 4 vs Exp. 2, paired per task | Built on branch `exp4-learned-fusion` and tested offline; see [Exp. 4](#exp-4-learned-fusion-built-branch-exp4-learned-fusion). Not yet run on PACE |
| H3, combined > both | Exp. 5 vs Exp. 3 and Exp. 4, paired per task | Not started |

Each comparison should report resolution rate, tool calls per issue and localization recall@k, plus the paired statistics described in [Analysis](#analysis-method).

## Design decisions (2026-11-30)

These changes from the proposal were made to fit the remaining time and PACE's GPU limits. The report should state them.

| Question | Decision | Reason | Effect on the paper |
|---|---|---|---|
| Frozen-model ontology run | Run Exp. 3's ontological state on frozen Gemma (no SFT or GRPO), queued after the 50-call baseline, as `agents/ontology/` | It needs no training code, so it gives a raw vs ontological comparison soonest | Tests an **inference-only variant of H1**, compared with Exp. 1. It does not test H2 or H3, which need the fusion encoder. Report it separately from the trained Exp. 3 |
| Exp. 2 training method | **Rejection-sampling fine-tuning first:** run the agent on training tasks, keep the successful runs, and train LoRA on them. Add GRPO steps only if time allows | One GRPO update needs a group of full 50-call runs per task, which takes hours of GPU time per step on PACE | Uses the same 0/1 resolution reward, but it's offline and filtered, not online GRPO. Describe it as an approximation of GRPO unless GRPO steps are added |
| Training data | **A SWE-Gym subset**, never the 112 evaluation tasks | Training on the evaluation tasks would leak the test set. Only 14 of the 112 give mixed rewards anyway | SWE-Gym tasks need their own package environments and code graphs. The cross-repository rotation in Section 4.1 is dropped; the 112 tasks remain the evaluation set |
| Model | **Gemma 4 12B** (`gemma-4-12b-it-qat-w4a16-ct`), the same as Exp. 1 | Keeps Exp. 2–5 directly comparable with the baseline | LoRA has to train on top of the 4-bit QAT checkpoint (QLoRA-style). vLLM can already serve the adapter for evaluation |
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
| Hardware | 4-minute runs: 1 × A100 40 GB, 16 CPUs. 50-call baseline, ontology and Exp. 2 evaluation: 1 × H100, H200, A100 80 GB or L40S, whichever is free first, with 4 CPUs and 48 GB. These were lowered from 8 CPUs and 64 GB while queued on 2026-11-30, because the H100/H200 nodes had idle GPUs but no free CPUs. Later that day the GPU list was broadened from H100/H200 only, because low fair-share priority kept the jobs waiting. Record each seed's GPU from the first line of its job log. Both: 4 tasks at a time |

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

## Exp. 1, 50-call budget (in progress)

- **Smoke test (2026-11-28, job 7379920):** one task (`fastapi_15661`) on an A100.
  - vLLM started and ran at about 78 tokens/s. The agent made 41 tool calls in 367 s and submitted a patch.
  - It wasn't resolved: the agent wrote `scripts/release.py` instead of the `scripts/prepare_release.py` that the tests import.
  - No harness errors.
- **Full run:** `baseline_12b_calls50_seed{1,2,3}`, job 7418352, submitted 2026-11-29 on H100/H200, broadened on 2026-11-30 to also accept A100 80 GB and L40S. Runs end at 50 tool calls, with 15 minutes only as a safety net. No speculative decoding. A first submission on A100s (job 7417306) waited behind other jobs for all 8 A100s and was cancelled before it started.
- **To fill in when it finishes:** the same tables as above, plus the budget-sensitivity comparison of the 50-call run against the 4-minute run on the same tasks.

## H1 variant: ontological state on frozen Gemma (queued)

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

- **Size limit:** each field has its own share of a 10,000-token budget (about 3.5 characters per token): `f_task` 6%, `f_structural` 10%, `f_dynamic` 24%, `f_history` 12%, and `f_semantic` the rest. Newest items win within a field, and the tool-call count, edit summary, last test run and submission status are always shown. Each request is counted with Gemma's own tokenizer and kept under 24,000 tokens, leaving room for 8,192 output tokens: the state shrinks first, and the oldest of the recent raw turns are dropped if that isn't enough (the latest turn is always kept). Character estimates weren't enough: on the seed-1 replay, real tokenization was a median of 3.6 characters per token but as low as 1.3 for `rich` terminal output, which would have put 14 of 2,741 requests over the limit and 9 over the full 32,768-token context. Each call's log records the counted request size and how many raw turns were kept.
- **Flat ablation** (`agents/ontology_flat/`): exactly the same items, chosen the same way, as plain text in the order they happened, without the five fields. Comparing it with `agents/ontology/` separates better structure from different information, as the proposal's grader suggested.
- **No compaction:** `run_eval.py` turns off context compaction for both state agents, because the plugin replaces the transcript and compaction would only add summarizing model calls. The raw-state agents keep it. The report should mention this difference.
- **Logging:** every state sent to the model is written to `<run>/part-*/ontology/<task>.jsonl`, with the state version, format and token estimates. `run.json` records the agent's `state.yaml`.
- **A graph caveat:** the benchmark's graphs store each `calls` edge in both directions, so the structural field reports call links without a direction.
- **Why the system prompt is unchanged:** so the comparison isolates the state representation. The state block explains itself in one line.

**Version 1 vs 2.** Version 1 kept only file names and line ranges in `f_semantic` and the number of edits per file in `f_dynamic`, so code read more than 3 tool calls earlier was gone; on the 112 seed-1 runs its state averaged about 1,600 characters, while the agent averaged 13 file reads per task. It also cut the whole state at 9,000 characters, and missed `f_structural` for `requests` and `httpx`, whose `src/` layout didn't match the graph's module names. Version 2 fixes all of these. **Jobs 7420536 and 7420537 were submitted with version 1,** so their results must be reported as version 1, or rerun with version 2. A run's version is in its `run.json` (`state.version`, missing in version 1).

**Local checks:**
- 2026-11-30, version 1: replaying baseline runs of `rich_3278` (5 tool calls) and `rich_3521` (19 tool calls) through the plugin gave a state of about 1.4k and 2.8k characters. The request shrank from 11 and 39 turns to 7. The turns alternate user and model, and each request ends on a user turn.
- 2026-11-30, version 2 (`tests/test_ontology_state.py`): over all 2,741 model calls of the 112 seed-1 runs, the state was a median of 6,214 tokens (maximum 10,000), and the estimated request a median of 14,260 (maximum 23,977, under 24,000). The state shrank to fit on 23 calls. Both formats contain identical items. For all 129 tasks, the initial state contains no added line from the reference patch or test patch. Token counts are estimates; Gemma's tokenizer wasn't used.

**Jobs (2026-11-30):** `ontology_12b_calls50_seed{1,2,3}`, with the same budgets, GPU and settings as the baseline, using **version 1** of the state.
- **Seed 1** (job 7420536) starts after the baseline (job 7418352) has ended. It doubles as the smoke test.
- **Seeds 2 and 3** (job 7420537) run one at a time, only if seed 1 succeeds.

**Analysis:**

```bash
python scripts/analyze_runs.py \
  --condition exp1=results/baseline_12b_calls50_seed* \
  --condition ontology=results/ontology_12b_calls50_seed* \
  --compare ontology:exp1
```

## Exp. 2: raw-state fine-tuning (in progress, branch `exp2-raw-state`)

The method follows the 2026-11-30 decisions: rejection-sampling fine-tuning on SWE-Gym tasks, Gemma 4 12B, LoRA, with GRPO steps only if time allows.

| Stage | What | Status |
|---|---|---|
| A. Training tasks | Convert a SWE-Gym subset to the harness format (`scripts/prepare_swegym.py`), build per-task packages (`scripts/build_task_envs.py`), then keep tasks whose reference patch passes and empty patch fails | Done: 236 valid tasks (moto 200, conan 36) in `tasks/swegym_valid.json` on PACE |
| B. Trajectories | Run the frozen raw-state agent (Exp. 1 setup) several times per valid training task, and keep resolved runs as SFT examples, converted from the run traces to chat format with tool calls | Collection agent, job and converter built and tested. Collection (job 7420538, 2 samples) is queued after validation and the baseline |
| C. LoRA SFT | Train a LoRA adapter for Gemma 4 12B on the kept runs | Built; rendering and masking tested locally. Training (job 7420742) is queued after collection |
| D. Evaluation | Serve the adapter with vLLM through `run_eval.py` and run 3 seeds × 112 tasks with the Exp. 1 settings | Built; job 7420743 is queued after training |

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

- **Collection agent** (`agents/collect_raw/`): the Exp. 1 agent with the same raw state, system prompt, tools and budgets (50 calls, 15 minutes). Only the temperature changes, from 0.2 to 0.8, so repeated samples differ and more tasks get at least one success.
- **Collection runs** (`slurm/collect_swegym.sbatch`, job 7420538): 2 samples (seeds 1–2) per valid SWE-Gym task, on H100/H200. The job starts after SWE-Gym validation (job 7420299) succeeds and the baseline has ended. More samples can be added later if too few tasks get a success.
- **SFT conversion** (`scripts/build_sft_data.py`): keeps only resolved runs and rebuilds each run's conversation from its trace, in the OpenAI chat format:
  - `system`: the agent's system prompt
  - `user`: the harness's task prompt
  - `assistant`: one per model turn, with the thought kept separate as `reasoning`, plus text and tool calls
  - `tool`: each tool's JSON result, as the model saw it
  
  The tool schemas are saved to `tools.json`, exactly as LiteLLM sends them to vLLM.
- **Filters:**
  - drop runs with malformed tool calls (unknown tools or argument names), so the adapter doesn't learn them
  - drop conversations over 110k characters (about vLLM's 32k-token context)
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
3. **Stop early if needed.** It stops if fewer than 50 examples are usable, or if any of the first 3 losses isn't finite. This check replaces a separate smoke-test job.
4. **Train.** LoRA settings:
   - rank 16, alpha 32, dropout 0.05
   - applied to q/k/v/o/gate/up/down projections in the language model only
   - AdamW at 1e-4, with 10% warmup then cosine decay
   - effective batch of 8 examples through gradient accumulation; gradient clipping at 1.0
   - bf16 with gradient checkpointing
   - epochs chosen from the data size: 3 below 150 examples, 2 below 400, else 1
   - 10% of tasks held out for a held-out loss each epoch
   
   Logits are computed only at target positions, since a full 32k-token sequence over the 262k vocabulary would need tens of GB. Gemma's final-logit softcap (30.0) is applied.
5. **Save** a PEFT adapter to `agents/raw_state_sft/adapters/raw_sft/`, saving early if the job nears its time limit.
6. **Check serving.** vLLM must load the adapter on the QAT checkpoint and complete one SWE-Gym task.

**Local check (2026-11-30):** I rendered the 33 format-test examples with the real tokenizer and template; no training ran. 32 were usable, with a median of 24k tokens and a maximum of 31.8k. 37% of tokens are targets, and the target runs start and end where intended: thought → call → `<|tool_response>`, with the tool output left as context.

### Stage D: evaluation

- **Agent:** `agents/raw_state_sft/` is the Exp. 1 agent plus `adapter: raw_sft`.
- **Missing-adapter guard:** `run_eval.py` now refuses to run an agent whose declared adapter is missing. Otherwise the harness would quietly serve the base model and the Exp. 2 numbers would really be Exp. 1's.
- **Runs:** `raw_sft_12b_calls50_seed{1,2,3}`, with the Exp. 1 settings: 50 calls, 15 minutes, the same GPU list (H100, H200, A100 80 GB or L40S), 4 tasks at a time, temperature 0.2.

**Jobs (2026-11-30):**
- **Download** of the bf16 weights: job 7420741 (CPU).
- **Training:** job 7420742, after collection (7420538) and the download succeed.
- **Evaluation:** job 7420743, at most 2 seeds at once, after training succeeds.

## Exp. 4: learned fusion (built, branch `exp4-learned-fusion`)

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

**Results:** to fill in.

## PACE job plan (2026-11-30)

At most 3 GPU jobs run at once. Phases are chained with Slurm dependencies, and arrays are throttled.

| Phase | Jobs | GPUs at once | Starts when |
|---|---|---|---|
| 1 | Exp. 1 baseline, seeds 1–3 (7418352) | 3 | GPUs are free |
| 2 | Ontology seed 1 (7420536), then seeds 2–3 one at a time (7420537); collection seeds 1–2 (7420538) | 1 + 2 | Baseline ended; collection also needs SWE-Gym validation |
| 3 | LoRA training: build the SFT data, check, train, then a serving check, all in one job (7420742) | 1 (+1 ontology) | Collection and the bf16 download succeed |
| 4 | Exp. 2 evaluation, seeds 1–3, at most 2 at once (7420743) | 2 (+1 ontology) | Training succeeds |
| CPU | SWE-Gym conversion (7420298), then validation (7420299); bf16 weights download (7420741) | 0 | Running or queued now |

## Analysis method

```bash
python scripts/analyze_runs.py \
  --condition exp1=results/baseline_12b_calls50_seed* \
  --condition exp2=results/raw_state_seed* \
  --condition exp3=results/ontology_seed* \
  --compare exp3:exp2 --compare exp2:exp1 \
  --json results/analysis.json
```

- **Resolution rate:** the mean over seeds, with a 95% bootstrap interval over tasks (each task's mean pass rate across seeds; 10,000 samples, fixed seed).
- **Paired comparisons:** H1–H3 compare conditions on the same tasks. For each task, the difference in mean pass rate between the two conditions, with:
  - a paired bootstrap 95% interval
  - an exact two-sided sign test over the tasks where the conditions differ
  
  With about 4 points of seed noise and an interval about 13 points wide, a gain should only be claimed if the paired interval excludes 0.
- **Secondary metrics:** tool calls per issue, how runs ended, the empty-patch rate, recall@{1,3,5,10}, edit recall and precision, and graph-tool use.
- **Keep fixed across compared conditions:** the GPU list (H100, H200, A100 80 GB or L40S, with each run's GPU recorded), 4 CPUs and 48 GB per job, concurrency (4), budgets (50 calls, 15 minutes), sampling settings, and speculative decoding (off).

## Data still needed

1. **Exp. 1 at the 50-call budget:** 3 seeds (running).
2. **SFT warm-start data:** successful multi-turn runs, not only reference diffs, so the model learns tool syntax. They must come from tasks outside the 112, such as SWE-Gym, to avoid training on the test set.
3. **SWE-Gym code graphs:** these have to be built for any SWE-Gym training tasks. Reuse the benchmark's AST pipeline.
4. **Exp. 2–5 evaluation runs:** 3 seeds × 112 tasks each, with the settings above. Save each run's archive in `reports/` and add its tables here.
