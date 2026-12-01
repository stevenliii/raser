#!/usr/bin/env python
"""Check everything an Exp. 4 evaluation job does, except running Gemma, on CPU in a few minutes.

  sbatch slurm/preflight_fusion.sbatch            (or: python scripts/preflight_fusion.py)

Uses the real harness, tokenizer, embedding table, trained encoder and code indexes:
  1. run_eval.py accepts agents/fusion: harness validation, model, no adapter, compaction on
  2. run_eval's install hook gives the harness's App a FusionStatePlugin, as in a real job
  3. a simulated task: first call (issue only), a file read, a second call; the block lands in
     the right place, LiteLLM turns it into the tool message Gemma will see, and the request is
     counted with Gemma's tokenizer
  4. one selection for every evaluation task, so every index loads and matches the embedder
  5. four tasks selecting at once, as with 4 tasks per GPU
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
    parser.add_argument('--agent', type=Path, default=ROOT / 'agents' / 'fusion')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--task-list', type=Path, default=ROOT / 'tasks' / 'valid_tasks.json')
    parser.add_argument('--model-path', type=Path, default=ROOT / 'models' / 'gemma-4-12b-it-qat-w4a16-ct')
    args = parser.parse_args()

    import run_eval  # sets the same environment variables as a real job
    import yaml
    from adk_submission import discover_adapters, validate_directory
    from adk_submission.discovery import discover_declared_models
    from google.adk.agents import LlmAgent
    from google.genai import types
    from swegemma.config import build_submission_limits
    from swegemma.harness import agent_runner

    import fusion_state as fs

    # 1. What run_eval.py checks before starting vLLM.
    tmp = Path(tempfile.mkdtemp(prefix='fusion_preflight_'))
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
    check('state is fusion', state.get('representation') == run_eval.FUSION, str(state.get('representation')))
    check('compaction stays on, as in the baseline', run_eval.events_compaction('fusion') is not None)
    encoder = ROOT / state['encoder']
    check('encoder exists', encoder.exists(), str(encoder))
    if FAILURES:
        sys.exit(f'Preflight failed: {FAILURES}')

    # 2. The install hook, exactly as run_eval.py calls it.
    started = time.time()
    part = tmp / 'part-001'
    original_app = agent_runner.App
    fs.install(data_dir=args.data_dir, part_dir=part, current_task=run_eval.CURRENT_TASK, state=state,
               encoder_path=encoder, embed_model=ROOT / state['embed_model'], tokenizer_path=args.model_path, seed=1)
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
    check('harness App gets the fusion plugin first', isinstance(plugin, fs.FusionStatePlugin), repr(plugin))
    if FAILURES:
        sys.exit(f'Preflight failed: {FAILURES}')

    # 3. A simulated task.
    class Request:
        def __init__(self, contents):
            self.contents = contents
            self.config = types.GenerateContentConfig(system_instruction='You are a software engineering agent.')

    prompt = types.Content(role='user', parts=[types.Part(text=tasks[task_id]['problem_statement'])])
    request = Request([prompt])
    asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
    first = request.contents[0].parts[-1].text or ''
    check('first call: block added to the task prompt', first.startswith('<repository_context>') and plugin.errors == 0,
          f'{len(first)} characters')
    index = plugin.index
    path = index.paths[0]
    lines = [i for i in index.by_path[path]]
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
    sent = request.contents[-1].parts[0].function_response.response
    check('second call: block added to the latest tool result only',
          'repository_context' in sent and 'repository_context' not in result and request.contents[0] is prompt
          and plugin.errors == 0)
    from google.adk.models.lite_llm import _content_to_message_param
    message = asyncio.run(_content_to_message_param(request.contents[-1], model='openai/gemma-4-12b-it-qat-w4a16-ct'))
    message = message[0] if isinstance(message, list) else message
    text = message.get('content') if isinstance(message, dict) else getattr(message, 'content', '')
    check('LiteLLM sends the block inside the tool message', '<repository_context>' in str(text),
          f'role {message.get("role") if isinstance(message, dict) else getattr(message, "role", "?")}')
    log = [json.loads(line) for line in (part / 'fusion' / f'{task_id}.jsonl').read_text().splitlines()]
    check('calls logged with Gemma token counts', len(log) == 2 and all(r.get('request_tokens') for r in log),
          f'request tokens {[r.get("request_tokens") for r in log]}, chosen {log[-1]["chosen_names"][:3]}')
    flags = dict(zip(log[-1]['pool'], log[-1]['flags']))
    check('opened file is flagged for the encoder', any(flags.get(i, [0])[0] for i in lines))

    # 4. Every evaluation task: index loads, matches the embedder, and selection works.
    started, failed, slowest, sizes = time.time(), [], 0.0, []
    for n, tid in enumerate(valid, 1):
        try:
            ix = fs.load_index(args.data_dir / state.get('index_dir', 'fusion_index'), tid)
            if ix.embedder != plugin.policy.embedder.name:
                raise RuntimeError(f'index built with {ix.embedder}')
            t0 = time.time()
            out = plugin.policy.decide(tasks[tid]['problem_statement'], fs.Recorder(), ix, None, 'request')
            slowest = max(slowest, time.time() - t0)
            sizes.append(len(ix))
            if not out['block']:
                raise RuntimeError('no block')
        except Exception as error:  # noqa: BLE001
            failed.append(f'{tid}: {type(error).__name__}: {error}')
    check(f'selection on all {len(valid)} evaluation tasks', not failed,
          f'{time.time() - started:.0f}s, slowest {slowest:.2f}s, entities {min(sizes, default=0)}-{max(sizes, default=0)}, '
          f'peak memory {rss_gb():.1f} GB' + (f'; first failure {failed[0]}' if failed else ''))

    # 5. Four tasks at once.
    try:
        ixs = [fs.load_index(args.data_dir / 'fusion_index', t) for t in valid[:4]]
        with ThreadPoolExecutor(4) as pool:
            outs = list(pool.map(lambda ix: plugin.policy.decide('fix the bug', fs.Recorder(), ix, None, 'x' * 50000),
                                 ixs * 5))
        check('four tasks selecting at once', all(o['block'] for o in outs))
    except Exception:  # noqa: BLE001
        check('four tasks selecting at once', False, traceback.format_exc(limit=3))

    shutil.rmtree(tmp, ignore_errors=True)
    if FAILURES:
        sys.exit(f'Preflight failed: {FAILURES}')
    print('Preflight passed: the GPU jobs should start cleanly')


if __name__ == '__main__':
    main()
