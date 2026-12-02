#!/usr/bin/env python
"""Check the ontology state's token estimate against Gemma's real tokenizer.

The plugin fits each request with Gemma's tokenizer (ontology_state.fit_request). This
replays baseline runs through the same fitting with the real tokenizer and reports the
characters per token, the largest request and any call still over the limit, so problems
show up before the GPU runs, not as context-length errors during them. CPU only; run it with slurm/check_state_tokens.sbatch.

  check_state_tokens.py results/baseline_12b_seed1
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import ontology_state as o  # noqa: E402


def replay(path: Path):
    """Yield (tool, args, result, text the turn adds to the request) for each tool call."""
    for step in json.loads(path.read_text(encoding='utf-8')).get('steps', []):
        if step.get('source') != 'agent' or not step.get('tool_calls'):
            continue
        raw = (step.get('observation') or {}).get('content')
        try:
            result = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            result = {'status': 'ok', 'output': raw}
        thought = step.get('message') or ''
        for call in step['tool_calls']:
            args = call.get('arguments') or {}
            yield call['function_name'], args, result or {'status': 'ok'}, thought + json.dumps(args) + str(raw or '')
            thought = ''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('run', type=Path, help='A finished run folder with part-*/traces')
    parser.add_argument('--model', type=Path, default=ROOT / 'models/gemma-4-12b-it-qat-w4a16-ct')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--keep-turns', type=int, default=6)
    parser.add_argument('--max-model-len', type=int, default=65536, help="vLLM's context, as in run_eval.py")
    parser.add_argument('--output-tokens', type=int, default=8192)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model))
    limit = args.max_model_len - args.output_tokens - 512  # as run_eval.py sets it
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False))  # noqa: E731
    with open(args.data_dir / 'tasks.jsonl', encoding='utf-8') as f:
        tasks = {t['instance_id']: t for t in map(json.loads, f)}

    ratios: dict[str, list[float]] = {'state': [], 'prompt': [], 'turns': []}
    requests, over, calls, dropped = [], [], 0, 0
    for path in sorted(args.run.glob('part-*/traces/trace_*.json')):
        task_id = path.stem.removeprefix('trace_')
        task = tasks[task_id]
        steps = json.loads(path.read_text(encoding='utf-8'))['steps']
        prompt = ''.join(s.get('message') or '' for s in steps if s['source'] in ('system', 'user'))
        prompt_tokens = count(prompt)
        ratios['prompt'].append(len(prompt) / max(1, prompt_tokens))
        graph = o.CodeGraph(next(iter(sorted((args.data_dir / 'graphs').glob(f'*_{task["base_commit"]}.json'))), None))
        state = o.OntologyState(task['problem_statement'], graph, 50)
        turns: list[str] = []
        fixed = prompt_tokens + o.TOOLS_TOKENS
        for tool, tool_args, result, turn in replay(path):
            state.record(tool, tool_args, result)
            turns.append(turn)
            chunks = turns[-(args.keep_turns // 2):]
            # Exactly what the plugin does, with the real tokenizer as its counter.
            text, keep, _, total = o.fit_request(state, 'structured', count, fixed, chunks, limit)
            state_tokens = count(text)
            ratios['state'].append(len(text) / max(1, state_tokens))
            recent = ''.join(chunks)
            if recent:
                ratios['turns'].append(len(recent) / max(1, count(recent)))
            dropped += keep < len(chunks)
            requests.append(total)
            if total > limit:
                over.append((task_id, len(turns), total))
            calls += 1

    print(f'{calls} model calls from {args.run}; estimate assumes {o.CHARS_PER_TOKEN} characters per token')
    for name, values in ratios.items():
        print(f'  {name:<7} characters per token: median {statistics.median(values):.2f}, min {min(values):.2f}')
    print(f'  request tokens: median {statistics.median(requests):.0f}, max {max(requests)} '
          f'(limit {limit}: context {args.max_model_len} minus {args.output_tokens} output and a 512 margin)')
    print(f'  calls that dropped older raw turns to fit: {dropped}')
    print(f'  calls over the limit: {len(over)}')  # only possible when the latest turn alone is too large
    for task_id, call, total in sorted(over, key=lambda x: -x[2])[:10]:
        print(f'    {task_id} call {call}: {total} tokens')


if __name__ == '__main__':
    main()
