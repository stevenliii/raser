#!/usr/bin/env python
"""Train Exp. 4's fusion encoder E_phi. CPU is enough: the encoder has about 3M parameters.

Stage 1, warm start (supervised localization, the encoder's counterpart of the SFT warm start):

  train_fusion.py warmstart --data-dir data/swegym --task-list tasks/swegym_valid.json \
      --runs results/collect_raw_seed*

  Each example is the agent's state at one model call: issue only (the first call), plus
  states replayed from Exp. 2's collection traces on the same SWE-Gym tasks, if given. The
  labels are the code entities the task's reference patch changes. Loss: softmax cross-entropy
  of the total probability on those entities among the candidate pool. 10% of tasks are held
  out; it reports held-out recall@k for the learned scores and for plain cosine retrieval.

Stage 2, GRPO (online RL on the 0/1 resolution reward, with Gemma's weights frozen):

  train_fusion.py grpo-tasks --runs results/collect_raw_seed* --out tasks/swegym_grpo.json
  (collect: slurm/collect_fusion.sbatch runs agents/collect_fusion G times per task)
  train_fusion.py grpo --runs results/collect_fusion_seed* --init results/train_fusion/selector_warm.pt

  Runs of the same task form a group. Each run's advantage is its reward minus the group mean,
  divided by the group's standard deviation; groups where every run got the same reward carry
  no signal and are skipped. The policy is the encoder's Plackett-Luce distribution over the
  top-k selections it sampled at each model call; the loss is GRPO's clipped surrogate on the
  per-call probability ratio against the collection-time encoder, plus a small pull back
  toward the warm-start weights.

Exp. 5 (--state combined) trains the same encoder on the combined state's inputs: states
are replayed into the ontology fields (scripts/combined_state.py), each field is its own
context type, and outputs go to results/train_combined/ instead of results/train_fusion/.
SWE-Gym tasks have no benchmark dependency graph, so in training their f_structural field
comes from a graph built from the code index.

Both stages refuse the 112 evaluation tasks. Each also writes the final checkpoint to
results/train_<state>/selector.pt, which the evaluation agents load.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import fusion_state as fs  # noqa: E402
from learned_fusion import (CANDIDATE_FLAGS, CONTEXT_TYPES, ONTOLOGY_TYPES, FusionEncoder,  # noqa: E402
                            selection_log_prob)

KS = (1, 3, 5, 10)
FINAL = ROOT / 'results' / 'train_fusion' / 'selector.pt'
# Per state: the context types, the folder for checkpoints and logs, and the run log folder.
STATES = {
    'fusion': {'types': CONTEXT_TYPES, 'dir': ROOT / 'results' / 'train_fusion', 'logs': 'fusion'},
    'combined': {'types': ONTOLOGY_TYPES, 'dir': ROOT / 'results' / 'train_combined', 'logs': 'combined'},
}
REPLAY_TOOL_CALLS = 50  # the evaluation budget, shown in f_history


def load_tasks(data_dir: Path) -> dict[str, dict]:
    with open(data_dir / 'tasks.jsonl', encoding='utf-8') as f:
        return {t['instance_id']: t for t in map(json.loads, f)}


def excluded_ids(path: Path) -> set[str]:
    return set(json.loads(path.read_text(encoding='utf-8'))) if path.exists() else set()


def check_not_eval(ids, excluded: set[str]) -> None:
    bad = sorted(set(ids) & excluded)
    if bad:
        raise SystemExit(f'{bad[:5]} are evaluation tasks: refusing to train on them')


def run_parts(runs: list[Path]) -> list[Path]:
    return [part for run in runs for part in sorted(run.glob('part-*'))]


def trace_paths(runs: list[Path]) -> dict[str, list[Path]]:
    out = defaultdict(list)
    for part in run_parts(runs):
        for trace in sorted((part / 'traces').glob('trace_*.json')):
            out[trace.stem.removeprefix('trace_')].append(trace)
    return out


def recorder(state) -> fs.Recorder:
    """The fusion recorder of a state (Exp. 4's Recorder, or the one inside Exp. 5's Tracker)."""
    return state if isinstance(state, fs.Recorder) else state.rec


def replayed_states(trace: Path, limit: int, new_state=fs.Recorder) -> list:
    """Copies of the state at each model call that made a tool call, evenly subsampled."""
    import copy

    rec, states = new_state(), []
    for kind, payload in fs.replay_trace(trace):
        if kind == 'model':
            if recorder(rec).actions:  # the empty state is added once per task already
                states.append(rec.snapshot() if hasattr(rec, 'snapshot') else copy.deepcopy(rec))
        else:
            rec.record(*payload)
    if len(states) > limit:
        step = len(states) / limit
        states = [states[int(i * step)] for i in range(limit)]
    return states


# --------------------------------------------------------------------------- warm start

def build_examples(args, tasks: dict, ids: list[str], embedder) -> tuple[list[dict], dict]:
    traces = trace_paths(args.runs) if args.runs else {}
    examples, stats = [], defaultdict(int)
    for n, task_id in enumerate(ids, 1):
        task = tasks[task_id]
        try:
            index = fs.CodeIndex(args.index_dir, task_id)
        except FileNotFoundError:
            stats['no index'] += 1
            continue
        gold = set(fs.gold_entities(index, task['patch']))
        if not gold:
            stats['no gold entity in index'] += 1
            continue
        if args.state == 'combined':
            import combined_state as cs

            graph = cs.graph_for(args.data_dir, task, index, fallback=True)
            stats['benchmark graph'] += bool(next(iter((args.data_dir / 'graphs').glob(f'*_{task.get("base_commit", "")}.json')), None))

            def new_state():
                return cs.Tracker(task['problem_statement'], graph, REPLAY_TOOL_CALLS)
        else:
            new_state = fs.Recorder
        states = [new_state()]
        for trace in traces.get(task_id, []):
            states += replayed_states(trace, args.states_per_run, new_state)
        union: dict[int, int] = {}
        task_examples = []
        for state in states:
            rec = recorder(state)
            if args.state == 'combined':
                feats = cs.featurize(embedder, task['problem_statement'], state.ontology, rec, index)
            else:
                feats = fs.featurize(embedder, task['problem_statement'], rec, index)
            pool, flags = list(feats.pool), feats.flags.tolist()
            in_pool = [i for i in pool if i in gold]
            live = len(pool)
            stats['states'] += 1
            stats['gold in pool'] += bool(in_pool)
            for i in sorted(gold - set(pool)):  # train on every gold entity, marked like a retrieval hit
                pool.append(i)
                flags.append([int(index.paths[i] in rec.files), 0, 0, int(i in rec.shown)])
            for i in pool:
                union.setdefault(i, len(union))
            query = (torch.nn.functional.normalize(feats.context_emb, dim=1)
                     * torch.where(feats.context_types == 0, 2.0, 1.0)[:, None]).sum(0)
            task_examples.append({
                'task': task_id, 'first_call': not rec.actions,
                'context': feats.context_emb.half(), 'types': feats.context_types,
                'pool': torch.tensor([union[i] for i in pool]), 'flags': torch.tensor(flags, dtype=torch.float32),
                'gold': torch.tensor([p for p, i in enumerate(pool) if i in gold]),
                'gold_in_pool': bool(in_pool), 'live': live,
                'cosine': index.cosine(query, pool),
                'gold_files': fs.gold_files(task['patch']), 'paths': [index.paths[i] for i in pool],
            })
        rows = torch.tensor(list(union), dtype=torch.long)
        cand = index.emb[rows].clone()
        for example in task_examples:
            example['cand'] = cand
        examples += task_examples
        stats['tasks'] += 1
        if n % 20 == 0:
            print(f'  featurized {n}/{len(ids)} tasks, {len(examples)} states', flush=True)
    return examples, dict(stats)


def multi_positive_loss(logits: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
    return torch.logsumexp(logits, 0) - torch.logsumexp(logits[gold], 0)


def recall(order: list[int], example: dict) -> dict[str, float]:
    gold = set(example['gold'].tolist())
    out = {}
    for k in KS:
        top = order[:k]
        out[f'entity@{k}'] = float(bool(gold & set(top)))
        files = {example['paths'][p] for p in top}
        out[f'file@{k}'] = len(files & example['gold_files']) / max(1, len(example['gold_files']))
    return out


def evaluate(encoder: FusionEncoder, examples: list[dict]) -> dict:
    """Held-out recall@k for learned scores and for cosine retrieval, on the realistic pool
    (gold entities that the pool missed count as misses)."""
    sums = defaultdict(float)
    counts = defaultdict(int)
    encoder.eval()
    with torch.no_grad():
        for ex in examples:
            logits = encoder(ex['context'], ex['types'], ex['cand'][ex['pool']], ex['flags'])
            for name, scores in (('learned', logits), ('cosine', ex['cosine'])):
                # Gold entities the live pool missed were appended for training only.
                order = [p for p in scores.argsort(descending=True).tolist() if p < ex['live']]
                for key, value in recall(order, ex).items():
                    for split in ('all', 'first_call' if ex['first_call'] else 'later_calls'):
                        sums[f'{name}/{split}/{key}'] += value
                        counts[f'{name}/{split}/{key}'] += 1
    encoder.train()
    out = {k: round(sums[k] / counts[k], 4) for k in sorted(sums)}
    out['gold_in_live_pool'] = round(sum(e['gold_in_pool'] for e in examples) / max(1, len(examples)), 4)
    return out


def warmstart(args) -> None:
    tasks = load_tasks(args.data_dir)
    ids = json.loads(args.task_list.read_text(encoding='utf-8')) if args.task_list else sorted(tasks)
    check_not_eval(ids, excluded_ids(args.exclude))
    rng = random.Random(args.seed)
    shuffled = sorted(ids)
    rng.shuffle(shuffled)
    held_ids = set(shuffled[: max(1, int(len(shuffled) * args.held_out))])
    embedder = fs.TokenEmbedder(args.embed_model)
    started = time.time()
    examples, stats = build_examples(args, tasks, ids, embedder)
    train = [e for e in examples if e['task'] not in held_ids]
    held = [e for e in examples if e['task'] in held_ids]
    print(json.dumps({**stats, 'train_states': len(train), 'held_out_states': len(held),
                      'minutes': round((time.time() - started) / 60, 1)}, indent=2), flush=True)
    if len(train) < args.min_states:
        raise SystemExit('Too few training states; check the index and task list')

    torch.manual_seed(args.seed)
    encoder = FusionEncoder(embedder.dim, args.attention_dim, args.heads, context_types=STATES[args.state]['types'])
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    log = open(args.log_dir / 'warmstart_log.jsonl', 'w', encoding='utf-8')
    baseline = evaluate(encoder, held)
    log.write(json.dumps({'epoch': 0, 'held_out': baseline}) + '\n')
    print('Before training:', json.dumps(baseline), flush=True)
    best, best_metric = None, -1.0
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train)
        total = 0.0
        optimizer.zero_grad(set_to_none=True)
        for n, ex in enumerate(train, 1):
            logits = encoder(ex['context'], ex['types'], ex['cand'][ex['pool']], ex['flags'])
            loss = multi_positive_loss(logits, ex['gold'])
            (loss / args.batch).backward()
            total += loss.item()
            if n % args.batch == 0 or n == len(train):
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        metrics = evaluate(encoder, held)
        record = {'epoch': epoch, 'train_loss': round(total / len(train), 4), 'held_out': metrics}
        log.write(json.dumps(record) + '\n')
        log.flush()
        print(json.dumps(record), flush=True)
        # Entity and file recall together: file@5 alone saturates on small repositories.
        metric = sum(metrics.get(f'learned/all/{k}', 0.0) for k in ('entity@1', 'entity@5', 'file@5'))
        if metric > best_metric:
            best_metric, best = metric, {k: v.clone() for k, v in encoder.state_dict().items()}
    encoder.load_state_dict(best)
    summary = {'stage': 'warmstart', 'state': args.state, 'embedder': embedder.name, 'data_dir': str(args.data_dir),
               'tasks': stats.get('tasks', 0), 'held_out_tasks': sorted(held_ids), 'train_states': len(train),
               'held_out_states': len(held), 'best_held_out_entity1_entity5_file5': best_metric, 'stats': stats,
               'before_training': baseline, 'after_training': evaluate(encoder, held),
               'runs': [str(r) for r in args.runs or []], 'context_types': list(encoder.context_types),
               'candidate_flags': CANDIDATE_FLAGS}
    encoder.save(args.out, **summary)
    (args.log_dir / 'warmstart_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    if not args.no_final:
        shutil.copyfile(args.out, args.final)
    print(f'Saved {args.out}' + ('' if args.no_final else f' and {args.final}'))


# --------------------------------------------------------------------------- GRPO

def grpo_tasks(args) -> None:
    """Training tasks for GRPO groups: tasks with mixed or some success in earlier runs first
    (all-zero groups give GRPO no signal), then a random fill."""
    valid = json.loads(args.task_list.read_text(encoding='utf-8'))
    check_not_eval(valid, excluded_ids(args.exclude))
    successes, attempts = defaultdict(int), defaultdict(int)
    for part in run_parts(args.runs or []):
        results = part / 'task_results.jsonl'
        if results.exists():
            for row in map(json.loads, filter(str.strip, results.read_text(encoding='utf-8').splitlines())):
                attempts[row['instance_id']] += 1
                successes[row['instance_id']] += bool(row.get('resolved'))
    rng = random.Random(args.seed)
    solved = [t for t in valid if successes[t]]
    rng.shuffle(solved)
    solved.sort(key=lambda t: successes[t] == attempts[t])  # mixed results first, always-solved after
    rest = [t for t in valid if not successes[t]]
    rng.shuffle(rest)
    chosen = (solved + rest)[: args.max_tasks]
    args.out.write_text(json.dumps(sorted(chosen), indent=1), encoding='utf-8')
    print(f'{len(chosen)} tasks to {args.out}: {sum(1 for t in chosen if successes[t])} with an earlier success '
          f'(from {sum(attempts.values())} earlier runs), the rest random')


def load_groups(args, tasks: dict) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for part in run_parts(args.runs):
        results = part / 'task_results.jsonl'
        if not results.exists():
            continue
        for row in map(json.loads, filter(str.strip, results.read_text(encoding='utf-8').splitlines())):
            log = part / STATES[args.state]['logs'] / f'{row["instance_id"]}.jsonl'
            if not log.exists():
                continue
            calls = [c for c in map(json.loads, filter(str.strip, log.read_text(encoding='utf-8').splitlines()))
                     if 'error' not in c and c['chosen'] and c['injected']]
            groups[row['instance_id']].append({'reward': float(bool(row.get('resolved'))), 'calls': calls,
                                               'run': f'{part.parent.name}/{part.name}'})
    return groups


def grpo(args) -> None:
    from learned_fusion import group_advantages

    tasks = load_tasks(args.data_dir)
    groups = load_groups(args, tasks)
    check_not_eval(groups, excluded_ids(args.exclude))
    encoder, init_meta = FusionEncoder.load(args.init)
    if encoder.context_types != STATES[args.state]['types']:
        raise SystemExit(f'{args.init} has context types {encoder.context_types}, not those of --state {args.state}')
    init_sha = fs.sha256(args.init)
    reference = {k: v.clone() for k, v in encoder.state_dict().items()}
    embedder = fs.TokenEmbedder(args.embed_model)
    stats = defaultdict(int)
    batches = []
    for task_id, runs in sorted(groups.items()):
        stats['groups'] += 1
        stats['runs'] += len(runs)
        stats['resolved'] += int(sum(r['reward'] for r in runs))
        if len(runs) < 2:
            stats['groups with one run'] += 1
            continue
        advantages = group_advantages(torch.tensor([r['reward'] for r in runs]))
        if advantages.abs().max() < 1e-6:
            stats['groups without signal'] += 1
            continue
        index = fs.CodeIndex(args.index_dir, task_id)
        union: dict[int, int] = {}
        items = []
        for run, advantage in zip(runs, advantages.tolist()):
            for call in run['calls']:
                if call['encoder_sha256'] != init_sha:
                    stats['calls from another encoder'] += 1
                if call['mode'] != 'sample':
                    raise SystemExit(f'{run["run"]}: selection was {call["mode"]}, GRPO needs sampled runs')
                context = [tuple(c) for c in call['context']]
                emb = embedder([t for _, t in context], keep_tail=[k == 'observation' for k, _ in context])
                for i in call['pool']:
                    union.setdefault(i, len(union))
                items.append({
                    'advantage': advantage, 'run': run['run'], 'calls': len(run['calls']),
                    'context': emb.half(), 'types': encoder.type_ids([k for k, _ in context]),
                    'pool': torch.tensor([union[i] for i in call['pool']]),
                    'flags': torch.tensor(call['flags'], dtype=torch.float32),
                    'chosen': torch.tensor(call['chosen']), 'temperature': call['temperature'],
                })
        if not items:
            continue
        cand = index.emb[torch.tensor(list(union))].clone()
        for item in items:
            item['cand'] = cand
        batches.append((task_id, items))
        stats['groups with signal'] += 1
        stats['calls'] += len(items)
    print(json.dumps(dict(stats), indent=2), flush=True)
    if not batches:
        raise SystemExit('No group has both resolved and unresolved runs: nothing to learn from. '
                         'Collect more samples per task, or more tasks.')

    def log_prob(item) -> torch.Tensor:
        logits = encoder(item['context'], item['types'], item['cand'][item['pool']], item['flags'])
        return selection_log_prob(logits / item['temperature'], item['chosen'])

    with torch.no_grad():
        encoder.eval()
        for _, items in batches:
            for item in items:
                item['old'] = log_prob(item)
        encoder.train()
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=0.0)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    log = open(args.log_dir / 'grpo_log.jsonl', 'w', encoding='utf-8')
    rng = random.Random(args.seed)
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(batches)
        totals = defaultdict(float)
        for task_id, items in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.zeros(())
            runs = len({i['run'] for i in items})
            for item in items:
                new = log_prob(item)
                ratio = torch.exp(new - item['old'])
                a = item['advantage']
                surrogate = torch.minimum(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a)
                # Each run counts equally, whatever its number of calls (GRPO's per-sequence mean).
                loss = loss - surrogate / (item['calls'] * runs)
                totals['kl'] += (item['old'] - new).item()
                totals['clipped'] += float(abs(ratio.item() - 1) > args.clip)
                totals['n'] += 1
            anchor = sum(((p - reference[n]) ** 2).sum() for n, p in encoder.named_parameters())
            loss = loss + args.anchor * anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            optimizer.step()
            totals['loss'] += loss.item()
        record = {'epoch': epoch, 'loss': round(totals['loss'] / len(batches), 5),
                  'approx_kl': round(totals['kl'] / totals['n'], 5),
                  'clipped_fraction': round(totals['clipped'] / totals['n'], 4)}
        log.write(json.dumps(record) + '\n')
        log.flush()
        print(json.dumps(record), flush=True)
    summary = {'stage': 'grpo', 'state': args.state, 'init': str(args.init), 'init_sha256': init_sha, 'init_stage': init_meta.get('stage'),
               'embedder': embedder.name, 'runs': [str(r) for r in args.runs], 'stats': dict(stats),
               'epochs': args.epochs, 'lr': args.lr, 'clip': args.clip, 'anchor': args.anchor}
    encoder.save(args.out, **summary)
    (args.log_dir / 'grpo_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    if not args.no_final:
        shutil.copyfile(args.out, args.final)
    print(f'Saved {args.out}' + ('' if args.no_final else f' and {args.final}'))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest='stage', required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--data-dir', type=Path, default=ROOT / 'data' / 'swegym')
    common.add_argument('--index-dir', type=Path, help='Default: <data-dir>/fusion_index')
    common.add_argument('--embed-model', type=Path, default=ROOT / 'models' / 'gemma-4-12b-it-qat-w4a16-ct')
    common.add_argument('--exclude', type=Path, default=ROOT / 'tasks' / 'valid_tasks.json',
                        help='Task ids that must never be trained on (the evaluation tasks)')
    common.add_argument('--state', choices=sorted(STATES), default='fusion',
                        help='fusion: Exp. 4 inputs; combined: Exp. 5, the ontology fields as inputs')
    common.add_argument('--log-dir', type=Path, help='Default: results/train_<state>')
    common.add_argument('--seed', type=int, default=0)
    common.add_argument('--no-final', action='store_true', help="Don't copy the result to <log-dir>/selector.pt")

    w = sub.add_parser('warmstart', parents=[common])
    w.add_argument('--task-list', type=Path, default=ROOT / 'tasks' / 'swegym_valid.json')
    w.add_argument('--runs', nargs='*', type=Path, default=[], help='Collection runs to replay, e.g. results/collect_raw_seed*')
    w.add_argument('--states-per-run', type=int, default=12)
    w.add_argument('--out', type=Path, help='Default: <log-dir>/selector_warm.pt')
    w.add_argument('--epochs', type=int, default=8)
    w.add_argument('--lr', type=float, default=3e-4)
    w.add_argument('--weight-decay', type=float, default=0.01)
    w.add_argument('--batch', type=int, default=16)
    w.add_argument('--held-out', type=float, default=0.1)
    w.add_argument('--min-states', type=int, default=20, help='Stop if fewer training states than this')
    w.add_argument('--attention-dim', type=int, default=256)
    w.add_argument('--heads', type=int, default=4)

    t = sub.add_parser('grpo-tasks', parents=[common])
    t.add_argument('--task-list', type=Path, default=ROOT / 'tasks' / 'swegym_valid.json')
    t.add_argument('--runs', nargs='*', type=Path, default=[], help='Earlier runs on these tasks, e.g. results/collect_raw_seed*')
    t.add_argument('--max-tasks', type=int, default=64)
    t.add_argument('--out', type=Path, default=ROOT / 'tasks' / 'swegym_grpo.json')

    g = sub.add_parser('grpo', parents=[common])
    g.add_argument('--runs', nargs='+', type=Path, required=True, help='results/collect_<state>_seed*')
    g.add_argument('--init', type=Path, help='Default: <log-dir>/selector_warm.pt')
    g.add_argument('--out', type=Path, help='Default: <log-dir>/selector_grpo.pt')
    g.add_argument('--epochs', type=int, default=4)
    g.add_argument('--lr', type=float, default=1e-4)
    g.add_argument('--clip', type=float, default=0.2)
    g.add_argument('--anchor', type=float, default=1e-3, help='L2 pull toward the warm-start weights')

    args = parser.parse_args()
    args.index_dir = args.index_dir or args.data_dir / 'fusion_index'
    if args.stage != 'grpo-tasks':
        args.log_dir = args.log_dir or STATES[args.state]['dir']
        # The evaluation agents load selector.pt from the state's default folder.
        args.final = STATES[args.state]['dir'] / 'selector.pt'
        args.final.parent.mkdir(parents=True, exist_ok=True)
        if args.stage == 'warmstart':
            args.out = args.out or args.log_dir / 'selector_warm.pt'
        else:
            args.init = args.init or args.log_dir / 'selector_warm.pt'
            args.out = args.out or args.log_dir / 'selector_grpo.pt'
    {'warmstart': warmstart, 'grpo-tasks': grpo_tasks, 'grpo': grpo}[args.stage](args)


if __name__ == '__main__':
    main()
