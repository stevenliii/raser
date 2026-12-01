#!/usr/bin/env python
"""Build Exp. 4's per-task code index: code entities, their call-graph neighbours and embeddings.

  build_code_index.py --data-dir data --task-list tasks/valid_tasks.json
  build_code_index.py --data-dir data/swegym --task-list tasks/swegym_valid.json

For each task it parses the non-test .py files of the repository snapshot with `ast` into
entities (each module's header, top-level functions and classes, and methods, with line
ranges), links them by calls and class membership, and embeds each one as the mean of Gemma's
input token embeddings over its name, path and source. It writes
<data-dir>/fusion_index/<task>.npz and .json.

The evaluation tasks and the SWE-Gym training tasks get exactly the same pipeline and the same
embedder, because the benchmark's own graphs and 256-d embeddings exist only for the
evaluation tasks and don't say which model made them. CPU only; rerunning skips finished tasks.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import fusion_state as fs  # noqa: E402


def parse_task(args: tuple[Path, str]) -> tuple[str, list[dict], list[list[int]], str]:
    snapshots, instance_id = args
    try:
        entities, neighbors = fs.build_index(fs.snapshot_files(snapshots, instance_id))
        return instance_id, entities, neighbors, ''
    except Exception as error:  # noqa: BLE001 - report and carry on with other tasks
        return instance_id, [], [], f'{type(error).__name__}: {error}'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--task-list', type=Path, help='JSON list of task ids (default: every task)')
    parser.add_argument('--out-dir', type=Path, help='Default: <data-dir>/fusion_index')
    parser.add_argument('--embed-model', type=Path, default=ROOT / 'models' / 'gemma-4-12b-it-qat-w4a16-ct',
                        help='Model folder with tokenizer.json and safetensors holding embed_tokens')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--batch', type=int, default=256)
    args = parser.parse_args()

    out_dir = args.out_dir or args.data_dir / 'fusion_index'
    with open(args.data_dir / 'tasks.jsonl', encoding='utf-8') as f:
        tasks = {t['instance_id']: t for t in map(json.loads, f)}
    ids = json.loads(args.task_list.read_text(encoding='utf-8')) if args.task_list else sorted(tasks)
    todo = [i for i in ids if not (out_dir / f'{i}.json').exists()]
    print(f'{len(ids)} tasks, {len(ids) - len(todo)} already indexed, {len(todo)} to build', flush=True)
    if not todo:
        return

    embedder = fs.TokenEmbedder(args.embed_model)
    print(f'Embedder {embedder.name}: {embedder.dim}-d', flush=True)
    report, started = {}, time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        for n, (instance_id, entities, neighbors, error) in enumerate(
                pool.map(parse_task, [(args.data_dir / 'snapshots', i) for i in todo]), 1):
            if error or not entities:
                report[instance_id] = {'error': error or 'no entities'}
                print(f'[{n}/{len(todo)}] {instance_id}: FAILED {error or "no entities"}', flush=True)
                continue
            texts = [fs.embedding_text(e) for e in entities]
            embeddings = fs.torch.cat([embedder(texts[i:i + args.batch]) for i in range(0, len(texts), args.batch)])
            fs.save_index(out_dir, instance_id, entities, neighbors, embeddings, embedder.name)
            # Sanity check only: how many reference-patch files the index covers.
            gold = fs.gold_files(tasks[instance_id].get('patch', ''))
            covered = len(gold & {e['path'] for e in entities})
            report[instance_id] = {'entities': len(entities), 'files': len({e['path'] for e in entities}),
                                   'edges': sum(map(len, neighbors)) // 2, 'gold_files_covered': f'{covered}/{len(gold)}'}
            print(f'[{n}/{len(todo)}] {instance_id}: {report[instance_id]} ({time.time() - started:.0f}s)', flush=True)
    path = out_dir / 'report.json'
    previous = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    path.write_text(json.dumps({**previous, **report}, indent=1), encoding='utf-8')
    failed = [k for k, v in report.items() if 'error' in v]
    print(f'Done: {len(report) - len(failed)} built, {len(failed)} failed. Report in {path}')
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
