#!/usr/bin/env python
"""Check everything an Exp. 5 evaluation job does, except running Gemma, on CPU in a few minutes.

  sbatch slurm/preflight_combined.sbatch            (or: python scripts/preflight_combined.py)

Uses the real harness, tokenizer, embedding table, trained encoder, code indexes and graphs:
  1. run_eval.py accepts agents/combined: harness validation, model, no adapter, compaction off
     (as for Exp. 3), an encoder trained on the ontology fields
  2. run_eval's install hook gives the harness's App a CombinedStatePlugin, as in a real job
  3. a simulated task: first call, a file read, a second call; the request is rebuilt as
     prompt + <agent_state> (with <selected_code> inside) + recent turns, counted with Gemma's
     tokenizer and under the limit run_eval derives from the 65,536-token context
  4. one state for every evaluation task, so every index and graph loads and the request fits
  5. four tasks building states at once, as with 4 tasks per GPU
Exits 1 on any failure.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import resource
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = '') -> None:
    print(f'[{"ok" if ok else "FAIL"}] {name}' + (f': {detail}' if detail else ''), flush=True)
    if not ok:
        FAILURES.append(name)


def rss_gb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**30 if sys.platform == 'darwin' else 2**20)  # bytes on macOS, KiB on Linux


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--agent', type=Path, default=ROOT / 'agents' / 'combined')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--task-list', type=Path, default=ROOT / 'tasks' / 'valid_tasks.json')
    parser.add_argument('--model-path', type=Path, default=ROOT / 'models' / 'gemma-4-12b-it-qat-w4a16-ct')
    parser.add_argument('--max-model-len', type=int, default=65536, help='As run_eval.py')
    args = parser.parse_args()

    import run_eval  # sets the same environment variables as a real job
    import yaml
    from adk_submission import discover_adapters, validate_directory
    from adk_submission.discovery import discover_declared_models
    from google.adk.agents import LlmAgent
    from google.genai import types
    from swegemma.config import build_submission_limits
    from swegemma.harness import agent_runner

    import combined_state as cs
    import fusion_state as fs
    from learned_fusion import ONTOLOGY_TYPES, FusionEncoder

    # 1. What run_eval.py checks before starting vLLM.
    tmp = Path(tempfile.mkdtemp(prefix='combined_preflight_'))
    agent_dir = run_eval.prepare_agent(args.agent, tmp, seed=1)
    try:
        validate_directory(agent_dir, limits=build_submission_limits()[0])
        check('harness accepts the agent folder', True)
    except Exception as error:  # noqa: BLE001
        check('harness accepts the agent folder', False, f'{type(error).__name__}: {error}')
    declared = discover_declared_models(agent_dir)
    check('agent declares the 12B QAT model', declared == {'gemma-4-12b-it-qat-w4a16-ct'}, str(sorted(declared)))
    adapters = set((getattr(discover_adapters(str(agent_dir)), 'adapters', None) or {}).keys())
    check('no LoRA adapter (frozen Gemma)', not adapters, str(sorted(adapters)))
    state = yaml.safe_load((agent_dir / 'state.yaml').read_text(encoding='utf-8'))
    budgets = yaml.safe_load((agent_dir / 'eval_config.yaml').read_text(encoding='utf-8'))['evaluation']
    ontology_budgets = yaml.safe_load((ROOT / 'agents/ontology/eval_config.yaml').read_text(encoding='utf-8'))['evaluation']
    check('state is combined', state.get('representation') == run_eval.COMBINED, str(state.get('representation')))
    check('compaction off, as for the ontology agents', run_eval.events_compaction(run_eval.COMBINED) is None)
    check('same budgets as agents/ontology', budgets == ontology_budgets, str(budgets))
    sampling = yaml.safe_load((agent_dir / 'configs' / 'sampling.yaml').read_text(encoding='utf-8'))
    state['request_tokens'] = args.max_model_len - int(sampling.get('max_output_tokens', 8192)) - 512
    encoder = ROOT / state['encoder']
    check('encoder exists', encoder.exists(), str(encoder))
    if encoder.exists():
        model, meta = FusionEncoder.load(encoder)
        check('encoder was trained on the ontology fields', model.context_types == ONTOLOGY_TYPES,
              f'{model.context_types}, stage {meta.get("stage")}')
    if FAILURES:
        sys.exit(f'Preflight failed: {FAILURES}')

    # 2. The install hook, exactly as run_eval.py calls it.
    started = time.time()
    part = tmp / 'part-001'
    original_app = agent_runner.App
    cs.install(data_dir=args.data_dir, part_dir=part, current_task=run_eval.CURRENT_TASK, state=state,
               encoder_path=encoder, embed_model=ROOT / state['embed_model'], tokenizer_path=args.model_path, seed=1,
               max_tool_calls=int(budgets['max_tool_calls']))
    check('install (encoder, embedding table, tokenizer)', True, f'{time.time() - started:.0f}s, peak memory {rss_gb():.1f} GB')
    tasks = {t['instance_id']: t for t in map(json.loads, open(args.data_dir / 'tasks.jsonl', encoding='utf-8'))}
    valid = json.loads(args.task_list.read_text(encoding='utf-8'))
    task_id = valid[0]
    token = run_eval.CURRENT_TASK.set(task_id)
    try:
        app = agent_runner.App(name='preflight', root_agent=LlmAgent(name='a', model='openai/x'))
    finally:
        run_eval.CURRENT_TASK.reset(token)
        agent_runner.App = original_app
    plugin = app.plugins[0] if app.plugins else None
    check('harness App gets the combined plugin first', isinstance(plugin, cs.CombinedStatePlugin), repr(plugin))
    if FAILURES:
        sys.exit(f'Preflight failed: {FAILURES}')
    check('task has the same dependency graph as Exp. 3 would load', True,
          f'{len(plugin.tracker.ontology.graph.nodes)} graph nodes')

    # 3. A simulated task.
    class Request:
        def __init__(self, contents):
            self.contents = contents
            self.config = types.GenerateContentConfig(system_instruction='You are a software engineering agent.')

    prompt = types.Content(role='user', parts=[types.Part(text=tasks[task_id]['problem_statement'])])
    request = Request([prompt])
    asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
    sent = request.contents[0].parts[-1].text or ''
    check('first call: <agent_state> with <selected_code> added to the task prompt',
          '<agent_state>' in sent and '<selected_code>' in sent and plugin.errors == 0, f'{len(sent)} characters')
    index = plugin.index
    path = index.paths[0]
    lines = list(index.by_path[path])
    content = '\n'.join(index.texts[i] for i in lines[:3])

    class Tool:
        name = 'read_file'
    result = {'status': 'ok', 'filepath': f'/workspace/{path}', 'content': content, 'start_line': 1}
    asyncio.run(plugin.after_tool_callback(tool=Tool(), tool_args={'filepath': f'/workspace/{path}'},
                                           tool_context=None, result=result))
    call = types.Content(role='model', parts=[types.Part(function_call=types.FunctionCall(
        name='read_file', args={'filepath': f'/workspace/{path}'}, id='call_1'))])
    response = types.Content(role='user', parts=[types.Part(function_response=types.FunctionResponse(
        name='read_file', response=result, id='call_1'))])
    request = Request([prompt, call, response])
    asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
    state_text = request.contents[0].parts[-1].text or ''
    check('second call: state rebuilt, recent turns kept, tool result unchanged',
          len(request.contents) == 3 and request.contents[-1].parts[0].function_response.response == result
          and '<code_viewed>' in state_text and path in state_text and plugin.errors == 0)
    log = [json.loads(line) for line in (part / 'combined' / f'{task_id}.jsonl').read_text().splitlines()]
    check('calls logged with Gemma token counts, under the request limit',
          len(log) == 2 and all(r.get('token_counter') == 'gemma' and r['request_tokens'] <= r['request_limit']
                                for r in log),
          f'request tokens {[r.get("request_tokens") for r in log]} of {log[-1].get("request_limit")}, '
          f'chosen {log[-1]["chosen_names"][:3]}')
    kinds = {k for k, _ in log[-1]['context']}
    check('encoder read every ontology field', kinds == set(ONTOLOGY_TYPES), str(sorted(kinds)))
    flags = dict(zip(log[-1]['pool'], log[-1]['flags']))
    check('opened file is flagged for the encoder', any(flags.get(i, [0])[0] for i in lines))

    # 4. Every evaluation task: index and graph load, the state builds and fits.
    started, failed, slowest, nodes = time.time(), [], 0.0, []
    for tid in valid:
        try:
            ix = fs.load_index(args.data_dir / state.get('index_dir', 'fusion_index'), tid)
            if ix.embedder != plugin.policy.embedder.name:
                raise RuntimeError(f'index built with {ix.embedder}')
            p = cs.CombinedStatePlugin(task_id=tid, problem=tasks[tid]['problem_statement'],
                                       graph=cs.graph_for(args.data_dir, tasks[tid]),
                                       max_tool_calls=int(budgets['max_tool_calls']), keep_turns=6,
                                       policy=plugin.policy, log_path=None, max_request_tokens=state['request_tokens'],
                                       index=ix)
            nodes.append(len(p.tracker.ontology.graph.nodes))
            t0 = time.time()
            p.prompt = types.Content(role='user', parts=[types.Part(text=tasks[tid]['problem_statement'])])
            _, record = p.build([p.prompt], 'system')
            slowest = max(slowest, time.time() - t0)
            if p.errors or not record['injected'] or record['request_tokens'] > record['request_limit']:
                raise RuntimeError(f'errors {p.errors}, injected {record["injected"]}, '
                                   f'request {record["request_tokens"]}')
        except Exception as error:  # noqa: BLE001
            failed.append(f'{tid}: {type(error).__name__}: {error}')
    check(f'state on all {len(valid)} evaluation tasks', not failed,
          f'{time.time() - started:.0f}s, slowest {slowest:.2f}s, {sum(1 for n in nodes if n)} with a graph, '
          f'peak memory {rss_gb():.1f} GB' + (f'; first failure {failed[0]}' if failed else ''))

    # 5. Four tasks at once.
    try:
        def one(tid):
            ix = fs.load_index(args.data_dir / 'fusion_index', tid)
            p = cs.CombinedStatePlugin(task_id=tid, problem='fix the bug', graph=cs.graph_for(args.data_dir, tasks[tid]),
                                       max_tool_calls=50, keep_turns=6, policy=plugin.policy, log_path=None,
                                       max_request_tokens=state['request_tokens'], index=ix)
            p.prompt = types.Content(role='user', parts=[types.Part(text='fix the bug ' * 2000)])
            return p.build([p.prompt], 'system')[1]['injected'] and not p.errors
        with ThreadPoolExecutor(4) as pool:
            outs = list(pool.map(one, valid[:4] * 5))
        check('four tasks building states at once', all(outs))
    except Exception:  # noqa: BLE001
        check('four tasks building states at once', False, traceback.format_exc(limit=3))

    shutil.rmtree(tmp, ignore_errors=True)
    if FAILURES:
        sys.exit(f'Preflight failed: {FAILURES}')
    print('Preflight passed: the GPU jobs should start cleanly')


if __name__ == '__main__':
    main()
