#!/usr/bin/env python
"""Convert a SWE-Gym subset into the harness's data layout, for Exp. 2 training tasks.

  prepare_swegym.py --out data/swegym --per-repo getmoto/moto=150 conan-io/conan=60 ...

Writes <out>/tasks.jsonl in the same format as the competition's tasks, and one snapshot per
task in <out>/snapshots/<instance_id>.tgz: the repository's files at the task's base commit
in a fresh one-commit git repository, so the agent can't read later history. It also links
<out>/sandbox and <out>/wheels to the competition's copies, which the harness expects next to
the snapshots. Then build environments and validate the tasks like the competition's:

  python scripts/build_task_envs.py --data-dir data/swegym --out-dir envs_swegym
  python scripts/run_eval.py --run-name swegym_reference --mode reference \
      --data-dir data/swegym --task-envs envs_swegym

None of these tasks overlap the 112 evaluation tasks, which come from other repositories.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARQUET_URL = ('https://huggingface.co/datasets/SWE-Gym/SWE-Gym/resolve/'
               'refs%2Fconvert%2Fparquet/default/train/0000.parquet')
# Pure-Python repositories whose packages install offline in the sandbox. pandas, modin,
# MONAI, dask and bokeh need compiled or very heavy dependencies; hydra generates its parser
# with ANTLR (Java) at install time; mypy's tests are .test data files the harness can't run;
# pydantic needs exact pydantic-core builds with no Python 3.13 wheels. So they're left out.
DEFAULT_PER_REPO = {
    'getmoto/moto': 300,
    'conan-io/conan': 70,
    'iterative/dvc': 40,
}
EVAL_REPOS = {'fastapi/fastapi', 'Textualize/rich', 'psf/requests', 'encode/httpx'}


def run(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True).stdout


def patch_files(patch: str) -> set[str]:
    return set(re.findall(r'^(?:---|\+\+\+) [ab]/(\S+)', patch, flags=re.M))


def load_rows(parquet: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(parquet).to_pylist()


def choose(rows: list[dict], per_repo: dict[str, int], max_files: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    chosen = []
    for repo, count in per_repo.items():
        if repo in EVAL_REPOS:
            raise SystemExit(f'{repo} is an evaluation repository')
        candidates = [r for r in rows if r['repo'] == repo and 0 < len(patch_files(r['patch'])) <= max_files
                      and r['test_patch'].strip() and r['FAIL_TO_PASS']]
        candidates.sort(key=lambda r: r['instance_id'])
        rng.shuffle(candidates)
        chosen += candidates[:count]
        print(f'{repo}: {min(count, len(candidates))} of {len(candidates)} eligible tasks')
    return chosen


def to_task(row: dict) -> dict:
    created = str(row['created_at']).replace(' ', 'T')
    if not created.endswith('Z'):
        created += 'Z'
    return {
        'instance_id': row['instance_id'],
        'repo': row['repo'],
        'base_commit': row['base_commit'],
        'patch': row['patch'],
        'test_patch': row['test_patch'],
        'problem_statement': row['problem_statement'],
        'hints_text': row.get('hints_text') or '',
        'created_at': created,
        'FAIL_TO_PASS': list(row['FAIL_TO_PASS'] or []),
        'PASS_TO_PASS': list(row['PASS_TO_PASS'] or []),
        'source': 'SWE-Gym',
        'version': row.get('version') or '',
    }


def mirror(repo: str, cache: Path) -> Path:
    """A full bare clone, so parallel `git archive` calls only read from it."""
    path = cache / (repo.replace('/', '__') + '.git')
    if not path.exists():
        run('git', 'clone', '--bare', '-q', f'https://github.com/{repo}.git', str(path))
    return path


def snapshot(task: dict, bare: Path, out: Path) -> str | None:
    target = out / f'{task["instance_id"]}.tgz'
    if target.exists():
        return None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / 'repo'
            work.mkdir()
            archive = subprocess.run(['git', 'archive', '--format=tar', task['base_commit']],
                                     cwd=bare, check=True, capture_output=True).stdout
            subprocess.run(['tar', 'xf', '-'], cwd=work, input=archive, check=True, capture_output=True)
            for args in (('init', '-q', '-b', 'main'), ('add', '-A'),
                         ('-c', 'user.name=raser', '-c', 'user.email=raser@localhost',
                          'commit', '-q', '-m', f'{task["repo"]} at {task["base_commit"][:12]}')):
                run('git', *args, cwd=work)
            partial = target.with_suffix('.tmp')
            with tarfile.open(partial, 'w:gz') as tar:
                tar.add(work, arcname='.')
            partial.replace(target)
    except subprocess.CalledProcessError as error:
        return f'{task["instance_id"]}: {(error.stderr or b"")[-300:]!r}'
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--out', type=Path, default=ROOT / 'data' / 'swegym')
    parser.add_argument('--parquet', type=Path, help='SWE-Gym parquet file; downloaded if missing')
    parser.add_argument('--per-repo', nargs='+', metavar='REPO=N',
                        help='Tasks to sample per repository (default: moto 300, conan 70, dvc 40)')
    parser.add_argument('--max-patch-files', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--cache', type=Path, help='Where to keep repository mirrors (default <out>/mirrors)')
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    parquet = args.parquet or args.out / 'swegym_train.parquet'
    if not parquet.exists():
        run('curl', '-sL', '--fail', '-o', str(parquet), PARQUET_URL)
    per_repo = dict(DEFAULT_PER_REPO)
    if args.per_repo:
        per_repo = {k: int(v) for k, v in (item.split('=') for item in args.per_repo)}

    tasks = [to_task(r) for r in choose(load_rows(parquet), per_repo, args.max_patch_files, args.seed)]
    with open(args.out / 'tasks.jsonl', 'w', encoding='utf-8') as f:
        for task in tasks:
            f.write(json.dumps(task) + '\n')
    for name in ('sandbox', 'wheels'):
        link = args.out / name
        if not link.exists():
            link.symlink_to((ROOT / 'data' / name).resolve())

    cache = args.cache or args.out / 'mirrors'
    cache.mkdir(parents=True, exist_ok=True)
    snapshots = args.out / 'snapshots'
    snapshots.mkdir(exist_ok=True)
    errors = []
    for repo in per_repo:
        repo_tasks = [t for t in tasks if t['repo'] == repo]
        if not repo_tasks:
            continue
        bare = mirror(repo, cache)
        with ThreadPoolExecutor(args.workers) as pool:
            errors += [e for e in pool.map(lambda t: snapshot(t, bare, snapshots), repo_tasks) if e]
        print(f'{repo}: snapshots done')
    print(f'Wrote {len(tasks)} tasks to {args.out}, {len(errors)} snapshot errors')
    for error in errors:
        print('  ' + error)


if __name__ == '__main__':
    main()
