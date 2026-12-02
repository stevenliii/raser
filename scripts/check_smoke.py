#!/usr/bin/env python
"""Check a state-agent smoke run before starting the full runs. Exits 1 if anything is wrong,
so Slurm jobs that depend on it with afterok never start.

  check_smoke.py results/ontology_v2_smoke --tasks 2

Checks that every task finished without a harness error (hitting a budget is fine), that the
plugin logged version-2 states counted with Gemma's tokenizer and within the request limit,
and that vLLM never rejected a request for its length.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ontology_state import DEFAULT_REQUEST_TOKENS, STATE_VERSION  # noqa: E402

CONTEXT_ERRORS = ('maximum context length', 'context length', 'BadRequestError', 'prompt is too long')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--tasks', type=int, required=True, help='How many tasks the run should have')
    parser.add_argument('--slack', type=int, default=1000, help='Tokens allowed over the request limit')
    args = parser.parse_args()

    problems: list[str] = []
    rows = [json.loads(line) for path in sorted(args.run.glob('part-*/task_results.jsonl'))
            for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(rows) != args.tasks:
        problems.append(f'{len(rows)} task results, expected {args.tasks}')
    for row in rows:
        error = str(row.get('error') or '')
        if error and not error.startswith('Agent exceeded'):
            problems.append(f'{row["instance_id"]}: {error[:200]}')
        print(f'{row["instance_id"]}: resolved={row.get("resolved")} tool_calls={row.get("tool_calls")} '
              f'duration={row.get("duration_seconds")} error={error[:80] or None}')

    logs = sorted(args.run.glob('part-*/ontology/*.jsonl'))
    if len(logs) < args.tasks:
        problems.append(f'state logs for {len(logs)} tasks, expected {args.tasks}')
    for log in logs:
        calls = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines() if line.strip()]
        if not calls:
            problems.append(f'{log.name}: no states logged')
            continue
        largest = max(c.get('request_tokens') or 0 for c in calls)
        counters = {c.get('token_counter') for c in calls}
        versions = {c.get('version') for c in calls}
        print(f'{log.stem}: {len(calls)} calls, largest request {largest} tokens, counter {counters}, '
              f'version {versions}, raw turns dropped on {sum(c["raw_chunks_kept"] < c["raw_chunks"] for c in calls)} calls')
        if counters != {'gemma'}:
            problems.append(f'{log.stem}: token counter {counters}, expected gemma')
        if versions != {STATE_VERSION}:
            problems.append(f'{log.stem}: state version {versions}, expected {STATE_VERSION}')
        limit = max(c.get('request_limit') or DEFAULT_REQUEST_TOKENS for c in calls)
        if largest > limit + args.slack:
            problems.append(f'{log.stem}: a request of {largest} tokens')
        if '<code_viewed>' not in calls[-1]['state'] and '<agent_state>' in calls[-1]['state']:
            problems.append(f'{log.stem}: the last state has no <code_viewed> section')

    for log in sorted(args.run.glob('part-*/vllm.log')):
        text = log.read_text(encoding='utf-8', errors='replace')
        for marker in CONTEXT_ERRORS:
            if marker in text:
                problems.append(f'{log}: contains "{marker}"')

    if problems:
        print('\nSMOKE CHECK FAILED:\n  ' + '\n  '.join(problems))
        sys.exit(1)
    print('\nSMOKE CHECK PASSED')


if __name__ == '__main__':
    main()
