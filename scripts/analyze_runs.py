#!/usr/bin/env python
"""Report the paper's metrics for one or more experimental conditions.

Each condition is a name and the run folders of its seeds:

  analyze_runs.py --condition exp1=results/baseline_12b_calls50_seed* \
                  --condition exp3=results/ontology_seed* \
                  --compare exp3:exp1 --json results/analysis.json

For each condition it reports resolution rate (mean over seeds, bootstrap interval over
tasks), per-repo rates, how runs ended, tool calls, tool use, tokens, empty patches and
file-level localization recall@k against the reference patch. --compare A:B adds a paired
per-task comparison: the difference in per-task pass rate with a paired bootstrap
interval, and an exact sign test over the tasks where the two conditions differ.
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from summarize import bootstrap_interval, load_run

ROOT = Path(__file__).resolve().parents[1]
FILE_TOOLS = ('read_file', 'edit_file', 'write_file')
GRAPH_TOOLS = ('get_code_neighbors', 'search_similar_code', 'get_code_subgraph')
KS = (1, 3, 5, 10)


def patch_files(patch: str) -> set[str]:
    """Files a unified diff touches. Reference patches have no `diff --git` lines, so read ---/+++."""
    return set(re.findall(r'^(?:---|\+\+\+) [ab]/(\S+)', patch, flags=re.M))


def gold_files(patch: str) -> list[str]:
    """Non-test files the reference patch changes."""
    return sorted(f for f in patch_files(patch) if not re.search(r'(^|/)tests?/|(^|/)test_', f))


def norm(path: str) -> str:
    path = path.strip().strip('"\'')
    for prefix in ('/workspace/', './'):
        if path.startswith(prefix):
            path = path[len(prefix):]
    return path


def tool_calls(trace: dict) -> list[tuple[str, dict]]:
    calls = []
    for step in trace.get('steps', []):
        raw = step.get('tool_calls')
        if not raw:
            continue
        if isinstance(raw, str):
            raw = ast.literal_eval(raw)
        for call in raw:
            calls.append((call.get('function_name', ''), call.get('arguments') or {}))
    return calls


def files_in_order(calls: list[tuple[str, dict]]) -> list[str]:
    """Files in the order the agent first read or changed them: its localization ranking."""
    seen: list[str] = []
    for name, args in calls:
        if name in FILE_TOOLS and isinstance(args.get('filepath'), str):
            path = norm(args['filepath'])
            if path not in seen:
                seen.append(path)
    return seen


def ending(row: dict) -> str:
    error = str(row.get('error') or '')
    if not error:
        return 'finished'
    if 'timeout' in error:
        return 'time_limit'
    if 'tool call' in error:
        return 'call_limit'
    return 'error'


def analyze_run(run_dir: Path, tasks: dict[str, dict], task_ids: set[str]) -> dict[str, dict]:
    """Per-task metrics for one run."""
    rows = load_run(run_dir)
    out: dict[str, dict] = {}
    for task_id in sorted(task_ids & rows.keys()):
        row = rows[task_id]
        part = next((p for p in sorted(run_dir.glob('part-*'), reverse=True)
                     if (p / 'traces' / f'trace_{task_id}.json').exists()), None)
        calls, tokens = [], {}
        if part:
            trace = json.loads((part / 'traces' / f'trace_{task_id}.json').read_text(encoding='utf-8'))
            calls = tool_calls(trace)
            tokens = trace.get('final_metrics') or {}
        patch_path = next((p / 'patches' / f'{task_id}.patch' for p in sorted(run_dir.glob('part-*'), reverse=True)
                           if (p / 'patches' / f'{task_id}.patch').exists()), None)
        agent_patch = patch_path.read_text(encoding='utf-8', errors='replace') if patch_path else ''
        gold = gold_files(tasks[task_id]['patch'])
        ranked = files_in_order(calls)
        edited = patch_files(agent_patch)
        out[task_id] = {
            'repo': row.get('repo', ''),
            'resolved': bool(row.get('resolved')),
            'ending': ending(row),
            'tool_calls': row.get('tool_calls') or 0,
            'duration_seconds': row.get('duration_seconds') or 0,
            'empty_patch': not (row.get('agent_patch_size') or 0),
            'submitted': any(name == 'submit_patch' for name, _ in calls),
            'tools': Counter(name for name, _ in calls),
            'prompt_tokens': tokens.get('total_prompt_tokens', 0),
            'completion_tokens': tokens.get('total_completion_tokens', 0),
            'gold_files': gold,
            'recall_at': {k: len(set(ranked[:k]) & set(gold)) / len(gold) if gold else math.nan for k in KS},
            'edit_recall': len(edited & set(gold)) / len(gold) if gold else math.nan,
            'edit_precision': len(edited & set(gold)) / len(edited) if edited and gold else math.nan,
        }
    return out


def mean(values) -> float:
    values = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
    return statistics.fmean(values) if values else math.nan


def summarize_condition(runs: dict[str, dict[str, dict]]) -> dict:
    seeds = {}
    for name, per_task in runs.items():
        rows = list(per_task.values())
        seeds[name] = {
            'tasks': len(rows),
            'resolved': sum(r['resolved'] for r in rows),
            'rate': mean(r['resolved'] for r in rows),
            'endings': dict(Counter(r['ending'] for r in rows)),
            'mean_tool_calls': mean(r['tool_calls'] for r in rows),
            'mean_duration_seconds': mean(r['duration_seconds'] for r in rows),
            'empty_patches': sum(r['empty_patch'] for r in rows),
            'called_submit_patch': sum(r['submitted'] for r in rows),
            # Runs that ended inside both limits, and how many of those were resolved.
            'finished': sum(r['ending'] == 'finished' for r in rows),
            'finished_resolved': sum(r['ending'] == 'finished' and r['resolved'] for r in rows),
            'limit_resolved': sum(r['ending'] != 'finished' and r['resolved'] for r in rows),
        }
    all_rows = [r for per_task in runs.values() for r in per_task.values()]
    per_task_rate: dict[str, list[float]] = defaultdict(list)
    repo_of: dict[str, str] = {}
    for per_task in runs.values():
        for task_id, r in per_task.items():
            per_task_rate[task_id].append(float(r['resolved']))
            repo_of[task_id] = r['repo']
    task_means = {t: statistics.fmean(v) for t, v in per_task_rate.items()}
    low, high = bootstrap_interval(list(task_means.values()))
    by_repo: dict[str, list[float]] = defaultdict(list)
    for task_id, value in task_means.items():
        by_repo[repo_of[task_id]].append(value)
    passes = Counter(int(round(sum(v))) for v in per_task_rate.values())
    tools = Counter()
    for r in all_rows:
        tools.update(r['tools'])
    rates = [s['rate'] for s in seeds.values()]
    return {
        'seeds': seeds,
        'mean_rate': mean(rates),
        'seed_range': (min(rates), max(rates)),
        'bootstrap_95': (low, high),
        'by_repo': {repo: {'tasks': len(v), 'rate': statistics.fmean(v)} for repo, v in sorted(by_repo.items())},
        'tasks_by_seeds_passed': dict(sorted(passes.items())),
        'mixed_tasks': sorted(t for t, v in per_task_rate.items() if 0 < sum(v) < len(v)),
        'always_solved': sorted(t for t, v in per_task_rate.items() if sum(v) == len(v)),
        'tool_use_per_run': {k: v / len(all_rows) for k, v in tools.most_common()},
        'runs_using_graph_tools': sum(any(r['tools'][g] for g in GRAPH_TOOLS) for r in all_rows),
        'runs': len(all_rows),
        'mean_prompt_tokens': mean(r['prompt_tokens'] for r in all_rows),
        'mean_completion_tokens': mean(r['completion_tokens'] for r in all_rows),
        'recall_at': {k: mean(r['recall_at'][k] for r in all_rows) for k in KS},
        'recall_at_resolved': {k: mean(r['recall_at'][k] for r in all_rows if r['resolved']) for k in KS},
        'recall_at_unresolved': {k: mean(r['recall_at'][k] for r in all_rows if not r['resolved']) for k in KS},
        'edit_recall': mean(r['edit_recall'] for r in all_rows),
        'edit_precision': mean(r['edit_precision'] for r in all_rows),
        'task_means': task_means,
    }


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial p-value for wins vs losses with p = 0.5."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def compare(a: dict, b: dict, samples: int = 10000) -> dict:
    shared = sorted(a['task_means'].keys() & b['task_means'].keys())
    diffs = [a['task_means'][t] - b['task_means'][t] for t in shared]
    rng = random.Random(0)
    boot = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(samples))
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    return {
        'tasks': len(shared),
        'mean_difference': statistics.fmean(diffs),
        'paired_bootstrap_95': (boot[int(0.025 * samples)], boot[int(0.975 * samples)]),
        'tasks_better': wins,
        'tasks_worse': losses,
        'sign_test_p': sign_test(wins, losses),
    }


def pct(x: float) -> str:
    return 'n/a' if math.isnan(x) else f'{x:.1%}'


def print_report(results: dict, comparisons: dict) -> None:
    for name, c in results.items():
        print(f'## {name}\n')
        print('| Run | Resolved | Rate | Finished | Time limit | Call limit | Errors | Calls | Empty patch | submit_patch |')
        print('|---|---|---|---|---|---|---|---|---|---|')
        for run, s in c['seeds'].items():
            e = s['endings']
            print(f"| {run} | {s['resolved']}/{s['tasks']} | {pct(s['rate'])} | {e.get('finished', 0)} | "
                  f"{e.get('time_limit', 0)} | {e.get('call_limit', 0)} | {e.get('error', 0)} | "
                  f"{s['mean_tool_calls']:.1f} | {s['empty_patches']} | {s['called_submit_patch']} |")
        low, high = c['bootstrap_95']
        print(f"\nMean {pct(c['mean_rate'])}, seed range {pct(c['seed_range'][0])} to {pct(c['seed_range'][1])}, "
              f"95% bootstrap over tasks {pct(low)} to {pct(high)}")
        print('By repo: ' + ', '.join(f"{r} {pct(v['rate'])} (n={v['tasks']})" for r, v in c['by_repo'].items()))
        print(f"Tasks by seeds passed: {c['tasks_by_seeds_passed']}")
        print('Recall@k: ' + ', '.join(f'@{k} {pct(v)}' for k, v in c['recall_at'].items()))
        print(f"Edit recall {pct(c['edit_recall'])}, edit precision {pct(c['edit_precision'])}")
        print(f"Runs using graph tools: {c['runs_using_graph_tools']}/{c['runs']}\n")
    for name, d in comparisons.items():
        low, high = d['paired_bootstrap_95']
        print(f"## {name}\n\nDifference {d['mean_difference']:+.1%} (paired 95% {low:+.1%} to {high:+.1%}), "
              f"better on {d['tasks_better']}, worse on {d['tasks_worse']}, sign test p = {d['sign_test_p']:.3f}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--condition', action='append', required=True, metavar='NAME=GLOB',
                        help='A condition and a glob for its seed run folders (repeatable)')
    parser.add_argument('--compare', action='append', default=[], metavar='A:B',
                        help='Paired comparison of condition A against B (repeatable)')
    parser.add_argument('--tasks', type=Path, default=ROOT / 'data' / 'tasks.jsonl')
    parser.add_argument('--task-list', type=Path, default=ROOT / 'tasks' / 'valid_tasks.json')
    parser.add_argument('--json', type=Path, help='Write all metrics here')
    args = parser.parse_args()

    tasks = {}
    with open(args.tasks, encoding='utf-8') as f:
        for line in f:
            task = json.loads(line)
            tasks[task['instance_id']] = task
    task_ids = set(json.loads(args.task_list.read_text(encoding='utf-8')))

    results = {}
    for spec in args.condition:
        name, pattern = spec.split('=', 1)
        dirs = sorted(Path(p) for p in glob.glob(pattern) if Path(p).is_dir())
        if not dirs:
            raise SystemExit(f'No run folders match {pattern}')
        results[name] = summarize_condition({d.name: analyze_run(d, tasks, task_ids) for d in dirs})
    comparisons = {}
    for spec in args.compare:
        a, b = spec.split(':')
        comparisons[f'{a} vs {b}'] = compare(results[a], results[b])

    print_report(results, comparisons)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({'conditions': results, 'comparisons': comparisons}, indent=2, default=str),
                             encoding='utf-8')
        print(f'Wrote {args.json}')


if __name__ == '__main__':
    main()
