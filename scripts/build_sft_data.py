#!/usr/bin/env python
"""Turn resolved agent runs into supervised fine-tuning examples (Exp. 2, rejection sampling).

  build_sft_data.py results/collect_raw_seed* --out data/sft/raw_state.jsonl

Reads each run's traces and keeps only runs whose patch resolved the task. Each example is
the conversation the model took part in, in the OpenAI chat format that chat templates and
LiteLLM use:

  system     the agent's system prompt
  user       the harness's task prompt
  assistant  {"reasoning": thought, "content": text, "tool_calls": [...]}, one per model turn
  tool       {"tool_call_id", "name", "content"}: the tool's JSON result as the model saw it

Runs with malformed tool calls (unknown tools or argument names) are dropped so the adapter
doesn't learn them. At most --per-task runs are kept per task, fewest tool calls first, so
easy tasks don't dominate. The tool schemas go to tools.json next to the output, exactly as
LiteLLM sends them to vLLM. Stage C decides how to render the examples (for example, with
earlier turns' reasoning removed, as Gemma's chat format expects).
"""
from __future__ import annotations

import argparse
import ast
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tool_schemas() -> list[dict]:
    """The harness's nine tools, as LiteLLM declares them to the model."""
    import swegemma.tools as tools
    from google.adk.models.lite_llm import _function_declaration_to_tool_param
    from google.adk.tools.function_tool import FunctionTool

    class Context:  # declarations only read signatures and docstrings
        pass

    return [_function_declaration_to_tool_param(FunctionTool(fn)._get_declaration())
            for fn in tools.create_tools(Context()).values()]


def parse(value):
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return value


def observation_texts(observation) -> list[str]:
    observation = parse(observation)
    if observation is None:
        return []
    items = observation if isinstance(observation, list) else [observation]
    texts = []
    for item in items:
        if isinstance(item, dict) and 'content' in item:
            content = item['content']
            texts.append(content if isinstance(content, str) else json.dumps(content))
        else:
            texts.append(json.dumps(item) if not isinstance(item, str) else item)
    return texts


def to_messages(trace: dict, allowed: dict[str, set[str]]) -> tuple[list[dict] | None, str]:
    """Rebuild the chat from an ATIF trace. Returns (messages, '') or (None, reason)."""
    steps = trace.get('steps', [])
    if len(steps) < 3 or steps[0].get('source') != 'system' or steps[1].get('source') != 'user':
        return None, 'unexpected trace start'
    messages = [{'role': 'system', 'content': steps[0]['message']},
                {'role': 'user', 'content': steps[1]['message']}]
    reasoning: list[str] = []
    text: list[str] = []
    for step in steps[2:]:
        extra = parse(step.get('extra')) or {}
        kind = extra.get('event_type') if isinstance(extra, dict) else None
        if step.get('source') == 'user':
            messages.append({'role': 'user', 'content': step.get('message', '')})
            continue
        if step.get('source') != 'agent':
            continue
        message = step.get('message') or ''
        if message:
            (reasoning if kind == 'thinking' else text).append(message)
        calls = parse(step.get('tool_calls')) or []
        if not calls:
            continue
        tool_calls = []
        for call in calls:
            name, args = call.get('function_name', ''), call.get('arguments') or {}
            if name not in allowed or not isinstance(args, dict) or not set(args) <= allowed[name]:
                return None, f'malformed call to {name}'
            tool_calls.append({'id': call.get('tool_call_id', f'call_{len(messages)}'), 'type': 'function',
                               'function': {'name': name, 'arguments': json.dumps(args)}})
        assistant = {'role': 'assistant', 'content': '\n'.join(text).strip(), 'tool_calls': tool_calls}
        if reasoning:
            assistant['reasoning'] = '\n'.join(reasoning).strip()
        messages.append(assistant)
        reasoning, text = [], []
        results = observation_texts(step.get('observation'))
        if len(results) != len(tool_calls):
            return None, 'tool results do not match calls'
        for call, result in zip(tool_calls, results):
            messages.append({'role': 'tool', 'tool_call_id': call['id'], 'name': call['function']['name'],
                             'content': result})
    if reasoning or text:
        final = {'role': 'assistant', 'content': '\n'.join(text).strip()}
        if reasoning:
            final['reasoning'] = '\n'.join(reasoning).strip()
        messages.append(final)
    if not any(m['role'] == 'assistant' for m in messages):
        return None, 'no assistant turns'
    return messages, ''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('runs', nargs='+', type=Path, help='Run folders, such as results/collect_raw_seed*')
    parser.add_argument('--out', type=Path, default=ROOT / 'data' / 'sft' / 'raw_state.jsonl')
    parser.add_argument('--per-task', type=int, default=2, help='Most resolved runs kept per task')
    parser.add_argument('--max-chars', type=int, default=110_000,
                        help='Drop longer conversations (about 32k tokens, vLLM\'s context limit)')
    parser.add_argument('--exclude', type=Path, default=ROOT / 'tasks' / 'valid_tasks.json',
                        help='Task ids that must never be trained on (the evaluation tasks)')
    args = parser.parse_args()

    schemas = tool_schemas()
    allowed = {s['function']['name']: set(s['function']['parameters'].get('properties', {})) for s in schemas}
    excluded = set(json.loads(args.exclude.read_text(encoding='utf-8'))) if args.exclude.exists() else set()

    candidates: dict[str, list[dict]] = defaultdict(list)
    skipped: Counter = Counter()
    runs_seen = 0
    for run in args.runs:
        for part in sorted(run.glob('part-*')):
            results = part / 'task_results.jsonl'
            if not results.exists():
                continue
            for line in results.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                runs_seen += 1
                task_id = row['instance_id']
                if task_id in excluded:
                    raise SystemExit(f'{task_id} is an evaluation task: refusing to train on it')
                if not row.get('resolved'):
                    skipped['unresolved'] += 1
                    continue
                trace_path = part / 'traces' / f'trace_{task_id}.json'
                if not trace_path.exists():
                    skipped['no trace'] += 1
                    continue
                messages, reason = to_messages(json.loads(trace_path.read_text(encoding='utf-8')), allowed)
                if messages is None:
                    skipped[reason] += 1
                    continue
                chars = sum(len(json.dumps(m)) for m in messages)
                if chars > args.max_chars:
                    skipped['too long'] += 1
                    continue
                candidates[task_id].append({
                    'instance_id': task_id, 'repo': row.get('repo', ''), 'run': f'{run.name}/{part.name}',
                    'tool_calls': row.get('tool_calls') or 0, 'chars': chars, 'messages': messages,
                })

    examples = []
    for task_id in sorted(candidates):
        kept = sorted(candidates[task_id], key=lambda e: (e['tool_calls'], e['chars']))[: args.per_task]
        skipped['over per-task limit'] += len(candidates[task_id]) - len(kept)
        examples += kept

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        for example in examples:
            f.write(json.dumps(example) + '\n')
    (args.out.parent / 'tools.json').write_text(json.dumps(schemas, indent=2), encoding='utf-8')
    stats = {
        'runs_seen': runs_seen,
        'examples': len(examples),
        'tasks': len({e['instance_id'] for e in examples}),
        'by_repo': dict(Counter(e['repo'] for e in examples)),
        'skipped': dict(skipped),
        'mean_assistant_turns': (sum(sum(m['role'] == 'assistant' for m in e['messages']) for e in examples)
                                 / max(1, len(examples))),
        'mean_chars': sum(e['chars'] for e in examples) / max(1, len(examples)),
    }
    args.out.with_suffix('.stats.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
