# Design decisions

The decisions that shape our results, with why we made them. Add a row whenever a choice would change what a reader of the paper needs to know: what we ran, how we measured it, or what we left out. Newest last within each section. `reports/paper.md` has the results; this file has the reasons.

Each row: date, decision, reason, and what it affects. Name who decided if it isn't obvious.

## Benchmark and environment

| Date | Decision | Reason | Affects |
|---|---|---|---|
| 2026-11-04 | Build a separate package environment for each task, with versions available on the task's date (`scripts/build_task_envs.py`) | The harness installs one set of newest packages for every task, so correct fixes failed on older tasks. Diagnosis credited to zbigniewkirchner's public notebook | Raised valid tasks from 47 to 112. Local scores aren't directly comparable to Kaggle's |
| 2026-11-04 | Evaluate on the 112 valid tasks (`tasks/valid_tasks.json`): reference patch passes, empty patch fails | Tasks that can't pass, or pass without a fix, only add noise | 17 public tasks excluded, many needing network access. `requests` (5) and `httpx` (1) are too small for per-repo claims |
| 2026-11-04 | Sandbox image pins pytest 8.4.2 and puts the task's code first on `PYTHONPATH` | Needed for reference patches to pass | Differs from Kaggle's setup; say so in the report |
| 2026-11-04 | Run the sandbox with rootless Podman on PACE, image built on a laptop with Docker | PACE has no Docker, and building with Podman there fails | Podman doesn't enforce the 4 GB / 2 CPU limits; network blocking works |
| 2026-11-04 | Always run through `scripts/run_eval.py`, never `swegemma eval` | The CLI ignores `eval_config.yaml` and leaves out context compaction and caching | All runs |
| 2026-11-04 | Gemma 4 12B (`gemma-4-12b-it-qat-w4a16-ct`) for every experiment | Fits one GPU; keeps all experiments comparable | All experiments |
| 2026-11-04 | Pin the Python stack: `google-adk` 1.36.1, `google-genai` 2.11.0, `litellm` 1.76.0, and for vLLM 0.19.1 `transformers` 5.13.1 and `fastapi` 0.136.1 (`scripts/setup_env.sh`) | Newer `litellm` failed every model call; newer `transformers` crashed vLLM at startup; newer `fastapi` broke vLLM's health checks | All runs; rebuild `.venv` with `setup_env.sh` rather than upgrading packages |
| 2026-11-04 | Use only GPUs with bfloat16 support (compute capability 8.0+): H100, H200, A100, L40S, A40. Not V100 or RTX 6000 (no bfloat16), not MI210 or R9700 (AMD) | The model needs bfloat16 | Slurm GPU requests |
| 2026-11-04 | Full dataset and model weights only on PACE, never on a laptop. Reimplement fixes ourselves rather than copying public notebook code or wheels, and credit the source | Storage and course norms | Laptops hold only the two sandbox-build tasks |

## Evaluation protocol

| Date | Decision | Reason | Affects |
|---|---|---|---|
| 2026-11-04 | Agent and harness settings from Kaggle's starter notebook: its sample system prompt, all 9 harness tools, context compaction (every 15 events, over 14,336 tokens) and context caching | Start from the reference setup so later changes are the only differences | All raw-state runs |
| 2026-11-05 | Sampling: temperature 0.2, top-p 0.95, thinking on. Per-task limits: 80 turns and 120 seconds per command, alongside the tool call and time limits | Low temperature for evaluation; limits from the starter setup | All evaluation runs (Exp 2 collection uses temperature 0.8) |
| 2026-11-05 | No in-context examples in the Exp 1 baseline, although the proposal mentioned them | Kept the baseline to the plain agent; retrieved examples would add a design choice nobody had specified | Say in the report that Exp 1 ran without in-context examples |
| 2026-11-05 | 4 tasks at a time on one GPU | Uses the GPU well without slowing each run much | Keep the same for every compared condition |
| 2026-11-05 | 3 seeds per condition; compare conditions per task on the same tasks (paired) | Seeds differ by about 4 points with nothing changed, and the 112-task interval is about 13 points wide | All comparisons. Claim a gain only if the paired interval excludes 0 |
| 2026-11-05 | Metrics: resolution rate first, plus tool calls per task, how runs ended, and localization recall@k (`scripts/analyze_runs.py`). Intervals by bootstrap over tasks (10,000 samples, fixed seed); paired comparisons with a paired bootstrap and a sign test | The proposal's metrics; per-task pairing because seed noise is large | All reported results |
| 2026-11-05 | Max output tokens 8,192 with a 4,096-token thinking budget | 16,384 overflowed the 32,768-token context | All runs |
| 2026-11-06 | **End runs at 50 tool calls, with 15 minutes only as a safety net** (`agents/gemma_baseline/eval_config.yaml`). The 4-minute runs stay as a separate result | The first baseline used a 4-minute limit to fit Kaggle's 12-hour window; 82 of seed 1's 87 limit hits were that time limit, which depends on GPU speed and how many tasks share it | Every experiment from here on compares against `baseline_12b_calls50`, not the 4-minute 18.8% |
| 2026-11-06 | n-gram speculative decoding stays off | 5-task test: output speed only about 9% higher, while the model wrote about 3 times as many tokens per task, so it changed behaviour | All runs |
| 2026-11-30 | GPU: first free H100, H200, A100 80 GB or L40S, 4 CPUs, 48 GB, 4 tasks at a time (Dylan) | Low fair-share priority left H100/H200-only jobs waiting overnight | Record each run's GPU (first line of its log). Runs end at 50 calls, so GPU should change speed, not results |
| 2026-11-30 | Results archives go in `reports/` in the repo, even though the repo is public and they contain task content | The class project is the priority, not Kaggle; scratch can be purged | Revisit if Kaggle's rules turn out to forbid it |

## Experiment 2: trained raw state (Dylan, branch `exp2-raw-state`)

| Date | Decision | Reason | Affects |
|---|---|---|---|
| 2026-11-30 | **Rejection-sampling fine-tuning instead of GRPO:** collect runs on training tasks, keep the resolved ones, LoRA SFT on them. GRPO only if time allows | One GRPO update needs a group of full 50-call runs per task, hours of GPU time per step | Describe it as an offline, filtered approximation of GRPO. Ronald decided on 2026-11-30 to skip adding GRPO for now |
| 2026-11-30 | Train on a SWE-Gym subset (236 valid tasks: moto 200, conan 36), never the 112 evaluation tasks | Training on the evaluation tasks would leak the test set | Cross-repository rotation from the proposal is dropped. SWE-Gym tasks have no code graphs or embeddings |
| 2026-11-30 | Only pure-Python SWE-Gym repositories (moto, conan, dvc sampled); tasks whose reference patch changes 1–3 files and that have FAIL_TO_PASS tests; sampled with seed 0 | The sandbox runs Python 3.13 offline; mypy, pydantic, hydra, pandas and similar need compiled packages, Java or a different test format | dvc produced no valid tasks |
| 2026-11-30 | Collection uses the frozen raw-state agent at temperature 0.8 | Repeated samples differ, so more tasks get at least one success | Training data comes from the Exp 1 agent's successes |
| 2026-11-30 | SFT data: resolved runs only, at most 2 per task (fewest tool calls first), dropping runs with malformed tool calls or over 110k characters; never any evaluation task. Training stops if fewer than 50 examples are usable | Keep easy tasks from dominating, don't teach bad tool syntax, fit the 32k context | Exp 2 training data, and trained Exp 3 if it reuses it |
| 2026-11-30 | LoRA rank 16, alpha 32, dropout 0.05 on all attention and MLP projections; AdamW 1e-4, 10% warmup then cosine, effective batch 8; loss only on the model's own thoughts, tool calls and final answer | Standard LoRA settings; tool results and prompts are context, not targets | Exp 2, and Exp 3 if trained, must use the same settings |
| 2026-11-30 | `run_eval.py` refuses an agent whose declared adapter is missing | Otherwise the harness silently serves the base model and "Exp 2" numbers would really be Exp 1's | All trained-agent runs |
| 2026-11-30 | Train LoRA on the bf16 Gemma 4 12B weights, serve it on the 4-bit QAT checkpoint | The QAT checkpoint is stored packed and can't be trained directly | State the mismatch in the paper |

## Experiment 3: ontological state (Ronald, branch `exp3-ontology-state`)

| Date | Decision | Reason | Affects |
|---|---|---|---|
| 2026-11-30 | Run Exp 3 on **frozen** Gemma first (no training), compared with the raw-state 50-call baseline | Needs no training code, so it gives an H1 result soonest; the proposal's grader asked for preliminary experiments | An inference-only test of H1; report it separately from a trained Exp 3 |
| 2026-11-30 | Build on Dylan's plugin (`scripts/ontology_state.py`) instead of a separate implementation | His wiring was sound and already queued; one implementation avoids two competing versions | Version 2 keeps his plugin, field names, recent raw turns and logging |
| 2026-11-30 | Work on our own branch, `exp3-ontology-state`, built on `exp2-raw-state`, and run on Ronald's PACE account | Work independently of Dylan's queue while reusing his code | Results live on Ronald's account; Dylan's version 1 jobs are separate |
| 2026-11-30 | Keep the system prompt, tools, budgets and sampling identical to the baseline; keep the last 6 raw turns; append the state to the task prompt's user turn; log every state sent | Only the state representation should differ; the latest raw turns let the model act on its last tool output | All Exp 3 runs |
| 2026-11-30 | **Version 2:** the state holds the code the agent viewed (with its edits applied) and its edits as diffs, not just file names and edit counts | In version 1, code read more than about 3 tool calls earlier disappeared; its state averaged about 1,600 characters while the agent averaged 13 file reads per task. Less information would confound H1 | Version 1 runs (Dylan's jobs 7420536/7420537) must be labelled as such; `run.json` records `state.version` |
| 2026-11-30 | Each field gets its own share of a 10,000-token budget instead of one 9,000-character cut | A single cut drops the last field (history) first | State size and contents |
| 2026-11-30 | The model sees readable section tags (`<task>`, `<code_viewed>`, `<related_code>`, `<changes_and_tests>`, `<actions_so_far>`) plus a one-line guide; the paper keeps the `f_*` names | A frozen model has never seen `f_semantic` and can't know what it means | `reports/paper.md` maps tags to fields |
| 2026-11-30 | **Flat ablation** (`agents/ontology_flat/`): the same items as plain text in the order they happened, without sections | The proposal's grader asked to separate better representation from better information. Flat vs raw measures information; ontology vs flat measures representation | 3 conditions: raw, flat, ontology |
| 2026-11-30 | Context compaction off for state runs; raw-state runs keep it | The state replaces the transcript, so compaction would only add summarizing model calls whose output is dropped | A difference between conditions to mention in the report |
| 2026-11-30 | Fit every request with Gemma's real tokenizer: shrink the state, then drop the oldest recent raw turns; the latest turn is always kept | Real tokenization went as low as 1.3 characters per token on `rich` terminal output; with a character estimate, 14 of 2,741 replayed requests went over the limit and 9 over the full context | Each call's log records the counted request size and raw turns kept |
| 2026-11-30 | A separate smoke test before the full runs, on `rich_2725` and `rich_4079`, the two tasks with the largest requests | The request-fitting change is new, and those tasks exercise it hardest; a bug found mid-run would mean restarting all runs | Full runs wait for it |
| 2026-11-30 | 3 seeds each of ontology and flat, queued together; later seeds can be cancelled if time runs out | Seed 1 of each already gives a rough answer; seeds 2–3 tighten it | GPU time before December 4 |
| 2026-11-30 | Fixed module names for `src/` layouts | `requests` and `httpx` paths never matched the graph, so their structural field was always empty (also in version 1) | Version 2 only |
| 2026-11-30 | **Freeze the state after the smoke test;** fix bugs, but don't adjust it for scores | The 112 tasks are the evaluation set; tuning on their results is tuning on the test set | All Exp 3 runs |
| 2026-11-30 | Compare against Dylan's `baseline_12b_calls50` runs instead of rerunning the baseline | Same code path, limits and GPU list for raw-state agents; saves 3 GPU jobs | Need his archives when they finish |
| 2026-11-30 | Planned: train Exp 3 on Dylan's successful collection runs, re-rendered in the ontology format, instead of a separate collection | Saves about 12 GPU hours, and Exp 2 and 3 then learn from identical successes, so only the input format differs | Weakness: those actions were chosen while seeing raw state. Optional; depends on Exp 2 finishing |

## Experiments 4 and 5: fusion

| Date | Decision | Reason | Affects |
|---|---|---|---|
| 2026-11-30 | Open: how learned vectors reach Gemma (soft-prompt vectors via vLLM prompt embeddings, or offline only) | The harness talks to vLLM in text with tool calls; whether vLLM 0.19 accepts prompt embeddings for Gemma 4 is untested | Decides whether Exp 4/5 can be evaluated on the 112 tasks. See `docs/next_steps.md` |
| 2026-11-30 | Open: compute our own code embeddings for all tasks with one model | The benchmark's 256-dimensional embeddings don't say which model made them, and SWE-Gym tasks have none | Training and evaluation inputs must come from the same embedding model |
| 2026-11-30 | Recommended scope by December 4: design plus a serving test, or an offline encoder trained with frozen Gemma; full evaluation on the 112 tasks is unlikely | No fusion code exists yet, and evaluation depends on the untested vector path | Decide with the Exp 4 owner after the serving test |
| 2026-11-30 | **Settles the first open row: `z_t` reaches Gemma as selected text.** The encoder scores code entities, and the top 5 are shown as a `<repository_context>` block (Steven) | vLLM takes prompt embeddings only as a whole prompt on the completions endpoint, without prefix caching, while the harness uses chat completions with tool calls; a 20k-token request would be over 100 MB of embeddings per call. Selection keeps the harness, vLLM and LoRA serving unchanged | Exp 4 and 5 can be evaluated on the 112 tasks with the same code path as the baseline. The paper should describe `z_t` as a learned selection over code, not as soft-prompt vectors |
| 2026-11-30 | **Settles the second open row:** our own code index for every task (`scripts/build_code_index.py`: `ast` entities, call and class edges), embedded as the mean of Gemma 4 12B's input token embeddings | The same pipeline and embedder for the evaluation and SWE-Gym tasks, and no extra model to download. The benchmark's graphs and 256-d embeddings exist only for the evaluation tasks | Weaker than a trained code-embedding model. The learned projections and cross-attention sit on top |
| 2026-11-30 | Keep the raw transcript and its compaction; put the block only in the latest message, as an extra field of the last tool result, or extra text on the first user turn | H2 compares fusion with raw state, so the transcript stays the same. Earlier turns stay unchanged, which keeps vLLM's prefix cache working, and old blocks don't pile up | The only difference from the raw-state agent is the block; each run logs it to `fusion/<task>.jsonl` |
| 2026-11-30 | Block: top 5 entities, each up to 1,500 characters, at most 7,000 characters (about 2,000 tokens). Entities are dropped until the request, counted with Gemma's tokenizer, is under 24,000 tokens | Same request limit as Exp 3, leaving room for 8,192 output tokens | All fusion runs |
| 2026-11-30 | **Train the encoder with Gemma frozen; LoRA isn't updated by GRPO.** Stage 1 is a supervised localization warm start on SWE-Gym reference patches. Stage 2 is GRPO on the encoder's sampled selections, if time allows | Joint LoRA and encoder GRPO needs a group of full 50-call runs per update, as Exp 2 found. The proposal's own mitigation for encoder instability was a stage with LoRA frozen | A deviation from the proposal's "updated together"; say so in the paper |
| 2026-11-30 | Two evaluation agents: `agents/fusion` (frozen Gemma, compared with Exp 1) and `agents/fusion_sft` (Exp 2's `raw_sft` adapter, compared with Exp 2 for H2) | Exp 2's adapter isn't trained yet; the frozen variant gives a result sooner, as Exp 3 did. With the same adapter, the fusion state is the only difference from Exp 2 | Report the frozen and trained comparisons separately |
| 2026-11-30 | GRPO collection (`agents/collect_fusion`): Gemma at the evaluation temperature 0.2, the encoder's top-k sampled with Gumbel noise at temperature 1.0, G = 4 runs per task, on up to 64 SWE-Gym tasks, those with an earlier success first | The selection should be the main source of variation within a group. All-zero groups give GRPO no signal, which the proposal named as a risk | The GRPO policy is the frozen model even when evaluated with Exp 2's adapter |
| 2026-11-30 | Evaluate exactly like the baseline: `slurm/baseline.sbatch` with `AGENT=agents/fusion…`, the same GPU list, 4 CPUs and 48 GB, 4 tasks at a time, 50 calls, 15 minutes, 3 seeds, n-gram speculation off | Only the state representation should differ | All Exp 4 runs |
| 2026-11-30 | `run_eval.py` refuses a fusion agent whose encoder is missing, copies the encoder into the run folder, and records its hash and training stage in `run.json` | Without the encoder, the run would quietly be the raw baseline, as with a missing adapter | All fusion runs |

## Project process

| Date | Decision | Reason | Affects |
|---|---|---|---|
| 2026-11-30 | Keep this file and `docs/next_steps.md` current; `AGENTS.md` (read by coding agents, and by Claude Code through `CLAUDE.md`) asks every collaborator to | Four people and several agents working in parallel on different branches | All contributors |
