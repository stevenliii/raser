#!/usr/bin/env python
"""Check an Exp. 4 smoke run before the full runs. Exits 1 if anything is wrong.

  check_fusion_smoke.py results/fusion_smoke --tasks 2

Checks that every task finished without a harness error (hitting a budget is fine), that the
fusion plugin logged a selection for every model call and injected a block on most of them,
that the run used the intended encoder, and that vLLM never rejected a request for its length.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CONTEXT_ERRORS = ('maximum context length', 'context length', 'BadRequestError', 'prompt is too long')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--tasks', type=int, required=True, help='How many tasks the run should have')
    parser.add_argument('--min-injected', type=float, default=0.8, help='Share of calls that must get a block')
    args = parser.parse_args()

    problems = []
    rows, calls = [], []
    for part in sorted(args.run.glob('part-*')):
        run = json.loads((part / 'run.json').read_text(encoding='utf-8'))
        state = run.get('state', {})
        if state.get('representation') != 'fusion' or not state.get('encoder_sha256'):
            problems.append(f'{part.name}: run.json has no fusion state or encoder hash')
        results = part / 'task_results.jsonl'
        if results.exists():
            rows += [json.loads(l) for l in results.read_text(encoding='utf-8').splitlines() if l.strip()]
        for log in sorted((part / 'fusion').glob('*.jsonl')):
            calls += [json.loads(l) for l in log.read_text(encoding='utf-8').splitlines() if l.strip()]
        vllm = part / 'vllm.log'
        if vllm.exists():
            text = vllm.read_text(encoding='utf-8', errors='replace')
            problems += [f'{part.name}/vllm.log mentions "{e}"' for e in CONTEXT_ERRORS if e in text]
    if len(rows) != args.tasks:
        problems.append(f'{len(rows)} task results, expected {args.tasks}')
    for row in rows:
        error = str(row.get('error') or '')
        if error and not error.startswith('Agent exceeded'):
            problems.append(f'{row["instance_id"]}: {error[:200]}')
    errors = [c for c in calls if 'error' in c]
    calls = [c for c in calls if 'error' not in c]
    if errors:
        problems.append(f'{len(errors)} plugin errors (first: {errors[0]["error"]}); see "traceback" in the fusion logs')
        print(errors[0].get('traceback', ''))
    if not calls:
        problems.append('no fusion logs: the plugin never ran')
    else:
        injected = sum(c['injected'] for c in calls) / len(calls)
        tokens = [c['request_tokens'] for c in calls if c.get('request_tokens')]
        print(f'{len(calls)} model calls, {injected:.0%} with a block, '
              f'mean block {sum(c["block_chars"] for c in calls) / len(calls):.0f} characters, '
              f'max request {max(tokens) if tokens else "not counted"} tokens, '
              f'slowest selection {max(c.get("seconds", 0) for c in calls):.2f}s')
        print('First selection:', calls[0]['chosen_names'])
        if injected < args.min_injected:
            problems.append(f'only {injected:.0%} of calls got a block')
        if not tokens:
            problems.append("requests weren't counted with Gemma's tokenizer")
    for row in rows:
        print(f'  {row["instance_id"]}: resolved={row.get("resolved")} tool_calls={row.get("tool_calls")}')
    if problems:
        print('SMOKE CHECK FAILED:\n  ' + '\n  '.join(problems))
        sys.exit(1)
    print('Smoke check passed')


if __name__ == '__main__':
    main()
