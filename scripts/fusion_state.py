"""Learned fusion state for Exp. 4 (agents/fusion, agents/fusion_sft, agents/collect_fusion).

The agent keeps the baseline's raw transcript, with the same compaction. Before every model
call this plugin runs the fusion encoder E_phi (learned_fusion/encoder.py) on heterogeneous
inputs and adds its output to the request:

  context (queries)  the issue in chunks, code the agent viewed or edited, its recent
                     actions and the latest tool output, each a mean-pooled Gemma token
                     embedding tagged with its type
  repository (keys)  candidate code entities from the task's code index
                     (scripts/build_code_index.py): a retrieval pool plus entities in files the
                     agent opened, their call-graph neighbours and entities named in the issue,
                     each tagged with those structural flags

E_phi scores every candidate; the top k (greedy for evaluation, Gumbel-sampled for GRPO
collection) are rendered as a <repository_context> block. The block goes into the latest
message only, as an extra field of the last tool result (or extra text on the first user
turn), so the message layout matches the baseline, earlier turns stay unchanged for vLLM's
prefix cache, and older blocks don't pile up in the context.

Why text and not soft-prompt vectors: vLLM takes prompt embeddings only for a whole prompt on
the completions endpoint, without prefix caching, and the harness talks to it through chat
completions with tool calls. A 20k-token request would be over 100 MB of embeddings per call.

Every call is logged to <part>/fusion/<task>.jsonl with the exact encoder inputs and the
selection, so scripts/train_fusion.py can recompute log-probabilities for GRPO.
"""
from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import re
import sys
import tarfile
import threading
import time
import traceback
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # learned_fusion; appended so scripts/ontology_state.py still wins

from learned_fusion import CANDIDATE_FLAGS, CONTEXT_TYPES, FusionEncoder, greedy_top_k  # noqa: E402

STATE_VERSION = 1
EMBED_TOKENS = 256           # tokens per embedded item (head of code, tail of outputs)
TASK_CHUNK_CHARS = 1500
TASK_CHUNKS = 4
CODE_ITEMS = 4
EDIT_ITEMS = 2
HISTORY_ITEMS = 8
OBSERVATION_CHARS = 3000
POOL_RETRIEVED = 200         # nearest entities to the context, by cosine similarity
POOL_IN_FILES = 60           # entities per recently opened file
POOL_FILES = 5
POOL_NEIGHBORS = 100
POOL_NAMED = 50
MAX_POOL = 400
ENTITY_CHARS = 1500
DEFAULT_TOP_K = 5
DEFAULT_BLOCK_CHARS = 7000   # about 2,000 tokens
# run_eval.py passes the limit from --max-model-len less the output tokens and a 512-token margin;
# this default is for the 65,536-token context every run uses since 2026-11-30.
DEFAULT_REQUEST_TOKENS = 65536 - 8192 - 512
TOOLS_TOKENS = 2000
HEADER = ('Code entities a learned selector ranks as most relevant to your current step, taken from the '
          'repository before your edits (files you changed may differ). Read a file before editing it.')
TEST_PATH = re.compile(r'(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$')
LOW_PRIORITY_PATH = re.compile(r'(^|/)(docs?|docs_src|examples?|benchmarks?|scripts)/')
IDENT = re.compile(r'`([A-Za-z_][\w.]*)`|\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+|[a-z]+(?:_[a-z0-9]+)+)\b')
VIEW_CMD = re.compile(r'^\s*(cat|head|tail|nl|sed\s+-n|less|more)\b')
PY_PATH = re.compile(r'[\w./-]+\.py\b')
LEADING_CD = re.compile(r'^\s*cd\s+\S+\s*&&\s*')
MAX_ENTITIES = 30000
CONTEXT_ITEM_CHARS = 4000     # embeddings read only the first 256 tokens; this keeps logs small
INDEX_CACHE_SIZE = 8


# --------------------------------------------------------------------------- embeddings

def load_embedding_table(model_dir: Path) -> torch.Tensor:
    """Gemma's input token embeddings [vocab, hidden] as float32, read without loading the model.

    The 4-bit QAT checkpoint quantizes linear layers only, so its embeddings are bf16. If a
    checkpoint stores them packed, use the full-precision models/gemma-4-12b-it instead.
    """
    from safetensors import safe_open

    found = []
    for path in sorted(Path(model_dir).glob('*.safetensors')):
        with safe_open(str(path), framework='pt') as f:
            for key in f.keys():
                if key.endswith('embed_tokens.weight') and 'per_layer' not in key:
                    found.append((len(key), key, path))
    if not found:
        raise SystemExit(f'No embed_tokens.weight in {model_dir}. Pass --embed-model models/gemma-4-12b-it')
    _, key, path = min(found)
    with safe_open(str(path), framework='pt') as f:
        table = f.get_tensor(key)
    if not table.is_floating_point():
        raise SystemExit(f'{key} in {path} is {table.dtype}, not floating point. Use models/gemma-4-12b-it')
    return table.float()


class TokenEmbedder:
    """Mean of Gemma's input token embeddings. Deterministic, the same for every task and
    split, and needs no extra model: the benchmark's own 256-d embeddings don't say which
    model made them, and SWE-Gym tasks have none."""

    def __init__(self, model_dir: Path, max_tokens: int = EMBED_TOKENS):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.table = load_embedding_table(model_dir)
        self.max_tokens = max_tokens
        self.dim = self.table.shape[1]
        self.name = f'gemma-token-mean:{Path(model_dir).name}:{self.max_tokens}'

    def token_ids(self, texts: list[str]) -> list[list[int]]:
        return self.tokenizer(list(texts), add_special_tokens=False)['input_ids']

    @torch.no_grad()
    def __call__(self, texts: list[str], keep_tail: list[bool] | bool = False) -> torch.Tensor:
        if not texts:
            return torch.zeros(0, self.dim)
        tails = keep_tail if isinstance(keep_tail, list) else [keep_tail] * len(texts)
        ids = []
        for row, tail in zip(self.token_ids(texts), tails):
            ids.append(row[-self.max_tokens:] if tail else row[: self.max_tokens])
        return bag_mean(ids, self.table)


def bag_mean(ids: list[list[int]], table: torch.Tensor) -> torch.Tensor:
    lengths = torch.tensor([len(row) for row in ids], dtype=torch.long)
    flat = torch.tensor([i for row in ids for i in row], dtype=torch.long)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)[:-1]])
    return torch.nn.functional.embedding_bag(flat, table, offsets, mode='mean')  # empty bags give zeros


class HashEmbedder:
    """Stand-in for tests on a laptop without Gemma's weights: hashed bag of words."""

    def __init__(self, dim: int = 64, max_tokens: int = EMBED_TOKENS):
        self.dim, self.max_tokens, self.name = dim, max_tokens, f'hash:{dim}'

    def __call__(self, texts: list[str], keep_tail: list[bool] | bool = False) -> torch.Tensor:
        out = torch.zeros(len(texts), self.dim)
        for i, text in enumerate(texts):
            words = re.findall(r'\w+', text.lower())
            for word in words[: self.max_tokens * 2]:
                out[i, zlib.crc32(word.encode()) % self.dim] += 1.0
            if words:
                out[i] /= len(words[: self.max_tokens * 2])
        return out


# --------------------------------------------------------------------------- code index

def module_name(path: str) -> str:
    return path[:-3].replace('/', '.').removesuffix('.__init__') if path.endswith('.py') else path


def _calls(node: ast.AST) -> set[str]:
    names = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)
        elif isinstance(sub, ast.ClassDef):
            names.update(b.id for b in sub.bases if isinstance(b, ast.Name))
    return names


def extract_entities(path: str, source: str) -> list[dict]:
    """Module header, top-level functions and classes, and methods, with line ranges."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    lines = source.splitlines()
    module = module_name(path)
    entities = []

    def add(node, name, kind):
        start = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
        end = node.end_lineno or node.lineno
        entities.append({'name': name, 'path': path, 'start': start, 'end': end, 'kind': kind,
                         'text': '\n'.join(lines[start - 1:end]), 'calls': _calls(node)})

    defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    header_end = min([min([n.lineno] + [d.lineno for d in n.decorator_list]) for n in defs], default=len(lines) + 1) - 1
    header = '\n'.join(lines[:header_end])
    if header.strip():
        entities.append({'name': module, 'path': path, 'start': 1, 'end': max(1, header_end), 'kind': 'module',
                         'text': header, 'calls': set()})
    for node in defs:
        if isinstance(node, ast.ClassDef):
            add(node, f'{module}.{node.name}', 'class')
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    add(child, f'{module}.{node.name}.{child.name}', 'method')
        else:
            add(node, f'{module}.{node.name}', 'function')
    return entities


def snapshot_files(snapshots: Path, instance_id: str, max_bytes: int = 1_000_000) -> dict[str, str]:
    """Non-test .py files of a task's repository snapshot (archive or folder), by repo path."""
    files: dict[str, str] = {}
    folder = snapshots / instance_id
    if folder.is_dir():
        for path in folder.rglob('*.py'):
            if path.is_file() and path.stat().st_size <= max_bytes:
                files[str(path.relative_to(folder))] = path.read_text(encoding='utf-8', errors='replace')
    else:
        archives = sorted(p for p in snapshots.glob(f'{instance_id}.*') if p.is_file())
        if not archives:
            raise FileNotFoundError(f'No snapshot for {instance_id} in {snapshots}')
        with tarfile.open(archives[0], 'r:*') as tar:
            for member in tar:
                if member.isfile() and member.name.endswith('.py') and member.size <= max_bytes:
                    data = tar.extractfile(member).read()
                    files[member.name.removeprefix('./')] = data.decode('utf-8', errors='replace')
    # Archives may wrap the repository in one folder; the agent sees it at /workspace.
    tops = {name.split('/', 1)[0] for name in files}
    if len(tops) == 1 and all('/' in name for name in files):
        top = tops.pop() + '/'
        files = {name.removeprefix(top): text for name, text in files.items()}
    return {name: text for name, text in files.items() if '/.' not in '/' + name and 'site-packages/' not in name}


def build_index(files: dict[str, str]) -> tuple[list[dict], list[list[int]]]:
    """Entities of non-test files and their neighbours (call by unique-ish name, class/method)."""
    entities = []
    for path in sorted(files):
        if not TEST_PATH.search(path):
            entities += extract_entities(path, files[path])
    if len(entities) > MAX_ENTITIES:
        entities.sort(key=lambda e: bool(LOW_PRIORITY_PATH.search(e['path'])))
        entities = sorted(entities[:MAX_ENTITIES], key=lambda e: (e['path'], e['start']))
    by_short: dict[str, list[int]] = {}
    for i, e in enumerate(entities):
        by_short.setdefault(e['name'].rsplit('.', 1)[-1], []).append(i)
    neighbors: list[set[int]] = [set() for _ in entities]
    owner: dict[str, int] = {e['name']: i for i, e in enumerate(entities) if e['kind'] == 'class'}
    for i, e in enumerate(entities):
        for name in e['calls']:
            targets = by_short.get(name, [])
            if 0 < len(targets) <= 3:
                for j in targets:
                    if j != i:
                        neighbors[i].add(j)
                        neighbors[j].add(i)
        if e['kind'] == 'method':
            j = owner.get(e['name'].rsplit('.', 1)[0])
            if j is not None:
                neighbors[i].add(j)
                neighbors[j].add(i)
    return entities, [sorted(n) for n in neighbors]


def embedding_text(entity: dict) -> str:
    return f'{entity["name"]}\n{entity["path"]}\n{entity["text"][:4000]}'


def save_index(out_dir: Path, instance_id: str, entities: list[dict], neighbors: list[list[int]],
               embeddings: torch.Tensor, embedder_name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ptr = np.zeros(len(neighbors) + 1, dtype=np.int64)
    ptr[1:] = np.cumsum([len(n) for n in neighbors])
    np.savez(out_dir / f'{instance_id}.npz', emb=embeddings.half().numpy(), nbr_ptr=ptr,
             nbr_idx=np.array([j for n in neighbors for j in n], dtype=np.int32),
             start=np.array([e['start'] for e in entities], dtype=np.int32),
             end=np.array([e['end'] for e in entities], dtype=np.int32))
    meta = {'embedder': embedder_name, 'names': [e['name'] for e in entities],
            'paths': [e['path'] for e in entities], 'kinds': [e['kind'] for e in entities],
            'texts': [e['text'][:ENTITY_CHARS] for e in entities]}
    (out_dir / f'{instance_id}.json').write_text(json.dumps(meta), encoding='utf-8')


class CodeIndex:
    def __init__(self, index_dir: Path, instance_id: str):
        arrays = np.load(index_dir / f'{instance_id}.npz')
        meta = json.loads((index_dir / f'{instance_id}.json').read_text(encoding='utf-8'))
        self.embedder = meta['embedder']
        self.names, self.paths, self.kinds, self.texts = meta['names'], meta['paths'], meta['kinds'], meta['texts']
        self.emb = torch.from_numpy(arrays['emb'])  # float16; the encoder casts the rows it uses
        norms = torch.cat([self.emb[i:i + 4096].float().norm(dim=1) for i in range(0, len(self.emb), 4096)]) \
            if len(self.emb) else torch.zeros(0)
        self.inv_norm = 1.0 / norms.clamp(min=1e-6)
        self.start, self.end = arrays['start'], arrays['end']
        ptr, idx = arrays['nbr_ptr'], arrays['nbr_idx']
        self.neighbors = [idx[ptr[i]:ptr[i + 1]].tolist() for i in range(len(self.names))]
        self.by_path: dict[str, list[int]] = {}
        self.by_short: dict[str, list[int]] = {}
        for i, (name, path) in enumerate(zip(self.names, self.paths)):
            self.by_path.setdefault(path, []).append(i)
            self.by_short.setdefault(name.rsplit('.', 1)[-1], []).append(i)

    def __len__(self) -> int:
        return len(self.names)

    def overlapping(self, path: str, start: int, end: int) -> list[int]:
        return [i for i in self.by_path.get(path, []) if self.start[i] <= end and start <= self.end[i]]

    def cosine(self, query: torch.Tensor, rows: list[int] | None = None) -> torch.Tensor:
        """Cosine similarity of entities (all, or `rows`) to a query, in chunks to bound memory."""
        query = query.float() / query.float().norm().clamp(min=1e-6)
        if rows is not None:
            idx = torch.tensor(rows, dtype=torch.long)
            return (self.emb[idx].float() @ query) * self.inv_norm[idx]
        parts = [(self.emb[i:i + 4096].float() @ query) for i in range(0, len(self.emb), 4096)]
        return (torch.cat(parts) if parts else torch.zeros(0)) * self.inv_norm


_INDEX_CACHE: OrderedDict = OrderedDict()
_INDEX_LOCK = threading.Lock()


def load_index(index_dir: Path, instance_id: str) -> CodeIndex:
    """Indexes of recent tasks, so finished tasks don't keep theirs in memory."""
    key = (str(index_dir), instance_id)
    with _INDEX_LOCK:
        if key in _INDEX_CACHE:
            _INDEX_CACHE.move_to_end(key)
            return _INDEX_CACHE[key]
    index = CodeIndex(index_dir, instance_id)
    with _INDEX_LOCK:
        _INDEX_CACHE[key] = index
        while len(_INDEX_CACHE) > INDEX_CACHE_SIZE:
            _INDEX_CACHE.popitem(last=False)
    return index


def changed_lines(patch: str) -> dict[str, set[int]]:
    """Old-file line numbers each file's hunks remove or insert at, from a unified diff."""
    out: dict[str, set[int]] = {}
    path, old = None, 0
    for line in patch.splitlines():
        if line.startswith('--- '):
            name = line[4:].split('\t')[0].strip()
            path = name[2:] if name.startswith('a/') else None
        elif line.startswith('+++ '):
            continue
        elif line.startswith('@@') and path:
            match = re.match(r'@@ -(\d+)', line)
            old = int(match.group(1)) if match else 0
        elif path and line.startswith('-'):
            out.setdefault(path, set()).add(old)
            old += 1
        elif path and line.startswith('+'):
            out.setdefault(path, set()).add(max(1, old))
        elif path and (line.startswith(' ') or line == ''):
            old += 1
    return out


def gold_entities(index: CodeIndex, patch: str) -> list[int]:
    """Entities the reference patch changes (training labels; never used for evaluation tasks)."""
    gold = set()
    for path, lines in changed_lines(patch).items():
        for i in index.by_path.get(path, []):
            if any(index.start[i] <= n <= index.end[i] for n in lines):
                gold.add(i)
    return sorted(gold)


def gold_files(patch: str) -> set[str]:
    return {p for p in changed_lines(patch) if not TEST_PATH.search(p)}


# --------------------------------------------------------------------------- agent state

def _short(text: Any, limit: int) -> str:
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + '…'


def _details(result: dict) -> dict:
    details = result.get('details') or {}
    if isinstance(details, str):
        try:
            details = ast.literal_eval(details)
        except (ValueError, SyntaxError):
            details = {}
    return details if isinstance(details, dict) else {}


def _output(result: dict) -> str:
    details = _details(result)
    parts = [str(result.get(k) or details.get(k) or '') for k in ('stdout', 'stderr', 'output', 'content')]
    text = '\n'.join(p for p in parts if p).strip()
    return text or str(result.get('error_message') or result.get('error') or '')


def _int(value: Any, default: int) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return default


def _repo_path(path: Any) -> str:
    return str(path or '').removeprefix('/workspace/').removeprefix('./')


@dataclass
class Recorder:
    """What the agent has done in one task, as the encoder's context inputs need it."""
    actions: list[str] = field(default_factory=list)
    views: list[tuple[str, int, int, str]] = field(default_factory=list)  # newest last
    edits: list[tuple[str, str]] = field(default_factory=list)
    files: OrderedDict = field(default_factory=OrderedDict)               # path -> last step, newest last
    last_output: str = ''
    shown: set[int] = field(default_factory=set)

    def _touch(self, path: str) -> None:
        if path.endswith('.py'):
            self.files.pop(path, None)
            self.files[path] = len(self.actions)

    def record(self, tool: str, args: dict, result: Any) -> None:
        result = result if isinstance(result, dict) else {'status': 'ok', 'output': result}
        ok = result.get('status') != 'error'
        path = _repo_path(args.get('filepath') or result.get('filepath'))
        output = _output(result)
        target = path
        if tool == 'read_file' and path:
            if ok:
                start = _int(result.get('start_line'), _int(args.get('start_line'), 1))
                text = str(result.get('content') or '')
                self.views.append((path, start, start + text.count('\n'), text))
                self.views = self.views[-20:]
            self._touch(path)
        elif tool == 'edit_file' and path:
            if ok:
                self.edits.append((path, f'- {args.get("old_string", "")}\n+ {args.get("new_string", "")}'))
            self._touch(path)
        elif tool == 'write_file' and path:
            if ok:
                self.edits.append((path, f'+ {args.get("content", "")}'))
            self._touch(path)
        elif tool == 'run_command':
            command = LEADING_CD.sub('', str(args.get('command', ''))).strip()
            if VIEW_CMD.match(command):
                for hit in PY_PATH.findall(command):
                    self._touch(_repo_path(hit))
            target = _short(command, 80)
        elif args:
            target = _short(json.dumps(args, default=str), 80)
        error = '' if ok else ' ERROR ' + _short(result.get('error_message') or result.get('error') or output, 80)
        self.actions.append(f'{tool} {target} ->{" ok" if ok else error}')
        self.last_output = output[-OBSERVATION_CHARS:]

    def context_items(self, problem: str) -> list[tuple[str, str]]:
        """(type, text) items for the encoder's query side, in a fixed order."""
        items = []
        problem = problem.strip()
        for i in range(0, min(len(problem), TASK_CHUNK_CHARS * TASK_CHUNKS), TASK_CHUNK_CHARS):
            items.append(('task', problem[i:i + TASK_CHUNK_CHARS]))
        for path, start, end, text in self.views[-CODE_ITEMS:]:
            items.append(('code', f'{path} lines {start}-{end}\n{text}'[:CONTEXT_ITEM_CHARS]))
        for path, diff in self.edits[-EDIT_ITEMS:]:
            items.append(('code', f'edit to {path}\n{diff}'[:CONTEXT_ITEM_CHARS]))
        for action in self.actions[-HISTORY_ITEMS:]:
            items.append(('history', action))
        if self.last_output:
            items.append(('observation', self.last_output))
        return items or [('task', '(empty issue)')]


def issue_names(problem: str) -> set[str]:
    names = set()
    for a, b in IDENT.findall(problem):
        token = a or b
        if len(token) > 3:
            names.add(token.rsplit('.', 1)[-1])
    return names


def candidate_pool(index: CodeIndex, query: torch.Tensor, rec: Recorder, named: set[str]) -> tuple[list[int], list[list[int]]]:
    """Candidate entity ids and their flags (CANDIDATE_FLAGS order)."""
    pool: dict[int, list[int]] = {}

    def add(i: int, flag: int | None) -> None:
        if i not in pool:
            if len(pool) >= MAX_POOL:
                return
            pool[i] = [0, 0, 0, 0]
        if flag is not None:
            pool[i][flag] = 1

    in_files = set()
    for path in list(rec.files)[-POOL_FILES:]:
        in_files.update(index.by_path.get(path, [])[:POOL_IN_FILES])
    viewed = set()
    for path, start, end, _ in rec.views[-CODE_ITEMS:]:
        viewed.update(index.overlapping(path, start, end))
    for path, _ in rec.edits[-EDIT_ITEMS:]:
        viewed.update(index.by_path.get(path, [])[:POOL_IN_FILES])
    neighbors = []
    for i in sorted(viewed):
        neighbors += [j for j in index.neighbors[i] if j not in neighbors]
    named_ids = [i for name in sorted(named) for i in index.by_short.get(name, [])[:3]][:POOL_NAMED]

    for i in named_ids:
        add(i, 2)
    for i in sorted(in_files):
        add(i, 0)
    for i in neighbors[:POOL_NEIGHBORS]:
        add(i, 1)
    if len(index):
        sims = index.cosine(query)
        for i in sims.topk(min(POOL_RETRIEVED, len(index))).indices.tolist():
            add(i, None)
    ids = list(pool)
    flags = []
    for i in ids:
        f = pool[i]
        f[0] = f[0] or int(i in in_files)
        f[2] = f[2] or int(index.names[i].rsplit('.', 1)[-1] in named)
        f[3] = int(i in rec.shown)
        flags.append(f)
    return ids, flags


@dataclass
class Features:
    context: list[tuple[str, str]]
    context_emb: torch.Tensor
    context_types: torch.Tensor
    pool: list[int]
    flags: torch.Tensor


def featurize(embedder, problem: str, rec: Recorder, index: CodeIndex) -> Features:
    items = rec.context_items(problem)
    emb = embedder([t for _, t in items], keep_tail=[k in ('observation',) for k, _ in items])
    types = torch.tensor([CONTEXT_TYPES.index(k) for k, _ in items], dtype=torch.long)
    weights = torch.where(types == 0, 2.0, 1.0)[:, None]  # the issue counts double in the retrieval query
    query = (torch.nn.functional.normalize(emb, dim=1) * weights).sum(0)
    pool, flags = candidate_pool(index, query, rec, issue_names(problem))
    return Features(items, emb, types, pool, torch.tensor(flags, dtype=torch.float32).reshape(-1, len(CANDIDATE_FLAGS)))


def score(encoder: FusionEncoder, feats: Features, index: CodeIndex) -> torch.Tensor:
    return encoder(feats.context_emb, feats.context_types, index.emb[feats.pool], feats.flags)


def choose(logits: torch.Tensor, k: int, mode: str, temperature: float, generator: torch.Generator | None) -> torch.Tensor:
    """Positions in the pool, in selection order (the Plackett-Luce order for log-probs)."""
    if mode == 'greedy':
        return greedy_top_k(logits, k)
    scaled = logits.detach() / temperature
    gumbel = -torch.empty_like(scaled).exponential_(generator=generator).log()
    return greedy_top_k(scaled + gumbel, k)


def render_block(index: CodeIndex, ids: list[int], max_chars: int) -> str:
    parts, used = [], len(HEADER) + 60
    for i in ids:
        text = index.texts[i]
        if len(text) > ENTITY_CHARS:
            text = text[:ENTITY_CHARS] + '\n…'
        part = f'### {index.paths[i]} lines {index.start[i]}-{index.end[i]} ({index.names[i]})\n{text}'
        if used + len(part) > max_chars:
            continue
        parts.append(part)
        used += len(part) + 2
    return f'<repository_context>\n{HEADER}\n\n' + '\n\n'.join(parts) + '\n</repository_context>' if parts else ''


# --------------------------------------------------------------------------- request editing

def content_text(contents: list) -> str:
    pieces = []
    for content in contents:
        for part in content.parts or []:
            pieces.append(part.text or '')
            if part.function_call:
                pieces.append(f'{part.function_call.name}{json.dumps(part.function_call.args or {}, default=str)}')
            if part.function_response:
                pieces.append(json.dumps(part.function_response.response or {}, default=str))
    return '\n'.join(pieces)


def inject(contents: list, block: str) -> list:
    """A copy of the request contents with the block in the latest message only."""
    from google.genai import types

    last = contents[-1].model_copy(deep=True)
    responses = [p for p in last.parts or [] if p.function_response]
    if responses:
        part = responses[-1]
        response = part.function_response.response
        response = dict(response) if isinstance(response, dict) else {'result': response}
        part.function_response.response = {**response, 'repository_context': block}
    else:
        last.parts = [*(last.parts or []), types.Part(text=block)]
    return [*contents[:-1], last]


# --------------------------------------------------------------------------- plugin

class FusionPolicy:
    """Shared by every task in a run: the encoder, the embedder and the selection settings.

    Tasks run concurrently, and a Hugging Face tokenizer can fail ("Already borrowed") when two
    threads use it at once, so each decision (embedding, scoring, token counting) holds a lock.
    A decision takes tens of milliseconds, next to seconds per model call.
    """

    def __init__(self, encoder: FusionEncoder, embedder, *, mode: str, temperature: float, top_k: int,
                 block_chars: int, max_request_tokens: int, count_tokens=None, encoder_sha: str = ''):
        if mode not in ('greedy', 'sample'):
            raise ValueError(f'selection must be greedy or sample, not {mode!r}')
        self.encoder = encoder.eval()
        self.embedder = embedder
        self.mode, self.temperature, self.top_k = mode, temperature, top_k
        self.block_chars, self.max_request_tokens = block_chars, max_request_tokens
        self.count = count_tokens
        self.encoder_sha = encoder_sha
        self.lock = threading.Lock()

    @torch.no_grad()
    def select(self, problem: str, rec: Recorder, index: CodeIndex, generator) -> tuple[Features, list[int]]:
        with self.lock:
            feats = featurize(self.embedder, problem, rec, index)
            if not feats.pool:
                return feats, []
            logits = score(self.encoder, feats, index)
            return feats, choose(logits, self.top_k, self.mode, self.temperature, generator).tolist()

    def decide(self, problem: str, rec: Recorder, index: CodeIndex, generator, request_text: str) -> dict:
        """Select entities and render the largest block that keeps the request under the limit."""
        feats, chosen = self.select(problem, rec, index, generator)
        ids = [feats.pool[p] for p in chosen]
        block, shown, request_tokens = '', [], None
        with self.lock:
            if ids and self.count:
                request_tokens = TOOLS_TOKENS + self.count(request_text)
            shown = list(ids)
            while shown:
                block = render_block(index, shown, self.block_chars)
                if not self.count or request_tokens + self.count(block) <= self.max_request_tokens:
                    break
                shown, block = shown[:-1], ''
        return {'feats': feats, 'chosen': chosen, 'ids': ids, 'shown': shown if block else [],
                'block': block, 'request_tokens': request_tokens}


try:
    from google.adk.plugins.base_plugin import BasePlugin
except ImportError:  # training and index jobs don't need the harness
    class BasePlugin:  # type: ignore[no-redef]
        def __init__(self, name: str):
            self.name = name


class FusionStatePlugin(BasePlugin):
    """Record tool calls; before each model call, add the encoder's selection to the request.

    The plugin never raises: any error is written to the task's log and the request goes to
    the model unchanged, so a bug here costs one block, not the task.
    """

    def __init__(self, *, task_id: str, problem: str, index: CodeIndex | None = None, policy: FusionPolicy,
                 log_path: Path | None, seed: int = 0, index_dir: Path | None = None):
        super().__init__(name='fusion_state')
        self.task_id, self.problem, self.policy = task_id, problem, policy
        self._index, self.index_dir = index, index_dir
        self.rec = Recorder()
        self.log_path = log_path
        self.calls = 0
        self.errors = 0
        self.generator = torch.Generator().manual_seed(zlib.crc32(f'{seed}:{task_id}'.encode()))

    @property
    def index(self) -> CodeIndex:
        # Loaded through a small cache, so a finished task's plugin doesn't pin its index in memory.
        return self._index if self._index is not None else load_index(self.index_dir, self.task_id)

    def _log(self, record: dict) -> None:
        if not self.log_path:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(record, default=str) + '\n')
        except OSError:
            pass

    def _error(self, where: str) -> None:
        self.errors += 1
        self._log({'call': self.calls, 'version': STATE_VERSION, 'error': where,
                   'traceback': traceback.format_exc(limit=8)})

    def _record(self, tool, tool_args, result) -> None:
        try:
            self.rec.record(getattr(tool, 'name', str(tool)), dict(tool_args or {}), result)
        except Exception:  # noqa: BLE001
            self._error('record')

    async def after_tool_callback(self, *, tool, tool_args, tool_context, result):
        self._record(tool, tool_args, result)
        return None

    async def on_tool_error_callback(self, *, tool, tool_args, tool_context, error):
        self._record(tool, tool_args, {'status': 'error', 'error': f'{type(error).__name__}: {error}'})
        return None

    async def before_model_callback(self, *, callback_context, llm_request):
        try:
            contents = list(llm_request.contents or [])
            if not contents or contents[-1].role == 'model':
                return None
            self.calls += 1
            started = time.time()
            system = llm_request.config.system_instruction if llm_request.config else None
            request_text = str(system or '') + '\n' + content_text(contents)
            index = self.index
            out = await asyncio.to_thread(self.policy.decide, self.problem, self.rec, index, self.generator,
                                          request_text)
            if out['block']:
                llm_request.contents = inject(contents, out['block'])
                self.rec.shown.update(out['shown'])
            feats = out['feats']
            self._log({
                'call': self.calls, 'version': STATE_VERSION, 'mode': self.policy.mode,
                'temperature': self.policy.temperature, 'top_k': self.policy.top_k,
                'encoder_sha256': self.policy.encoder_sha, 'context': feats.context, 'pool': feats.pool,
                'flags': feats.flags.int().tolist(), 'chosen': out['chosen'],
                'chosen_names': [index.names[i] for i in out['ids']], 'injected': bool(out['block']),
                'shown': len(out['shown']), 'block_chars': len(out['block']),
                'request_tokens': out['request_tokens'], 'seconds': round(time.time() - started, 3),
            })
        except Exception:  # noqa: BLE001
            self._error('before_model')
        return None


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install(*, data_dir: Path, part_dir: Path, current_task, state: dict, encoder_path: Path,
            embed_model: Path, tokenizer_path: Path | None, seed: int | None) -> None:
    """Give every task's ADK App its own FusionStatePlugin, sharing one encoder and embedder."""
    from google.adk.apps.app import App
    from swegemma.harness import agent_runner

    torch.set_num_threads(2)
    encoder, _ = FusionEncoder.load(encoder_path)
    if encoder.context_types != CONTEXT_TYPES:
        raise SystemExit(f'{encoder_path} was trained on context types {encoder.context_types}; Exp. 4 needs '
                         f'{CONTEXT_TYPES} (an Exp. 5 encoder goes with agents/combined)')
    embedder = TokenEmbedder(embed_model)
    if encoder.config['input_dim'] != embedder.dim:
        raise SystemExit(f'Encoder expects {encoder.config["input_dim"]}-d inputs, embedder gives {embedder.dim}')
    count_tokens = None
    if tokenizer_path and (Path(tokenizer_path) / 'tokenizer.json').exists():
        tokenizer = embedder.tokenizer if Path(tokenizer_path) == Path(embed_model) else None
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))

        def count_tokens(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False))

    policy = FusionPolicy(
        encoder, embedder, mode=state.get('selection', 'greedy'),
        temperature=float(state.get('selection_temperature', 1.0)), top_k=int(state.get('top_k', DEFAULT_TOP_K)),
        block_chars=int(state.get('block_chars', DEFAULT_BLOCK_CHARS)),
        max_request_tokens=int(state.get('request_tokens', DEFAULT_REQUEST_TOKENS)),
        count_tokens=count_tokens, encoder_sha=sha256(encoder_path))
    index_dir = data_dir / state.get('index_dir', 'fusion_index')
    tasks = {}
    with open(data_dir / 'tasks.jsonl', encoding='utf-8') as f:
        for line in f:
            task = json.loads(line)
            tasks[task['instance_id']] = task

    def app_with_state(**kwargs):
        task_id = current_task.get()
        index = load_index(index_dir, task_id)
        if index.embedder != embedder.name:
            raise RuntimeError(f'{task_id}: index built with {index.embedder}, running with {embedder.name}')
        plugin = FusionStatePlugin(task_id=task_id, problem=tasks[task_id]['problem_statement'], index_dir=index_dir,
                                   policy=policy, log_path=part_dir / 'fusion' / f'{task_id}.jsonl', seed=seed or 0)
        # First, because a plugin that returns a value stops later plugins' callbacks.
        kwargs['plugins'] = [plugin, *kwargs.get('plugins', [])]
        return App(**kwargs)

    agent_runner.App = app_with_state


# --------------------------------------------------------------------------- trace replay

def replay_trace(path: Path):
    """Yield ('model', None) before each model call that made tool calls, then
    ('tool', (name, args, result)) for each of its calls, from an archived trace."""
    yield from replay_trace_steps(json.loads(Path(path).read_text(encoding='utf-8')).get('steps', []))


def replay_trace_steps(steps: list[dict]):
    for step in steps:
        if step.get('source') != 'agent' or not step.get('tool_calls'):
            continue
        calls = step['tool_calls']
        if isinstance(calls, str):
            calls = ast.literal_eval(calls)
        observation = step.get('observation') or {}
        if isinstance(observation, str):
            try:
                observation = ast.literal_eval(observation)
            except (ValueError, SyntaxError):
                observation = {'content': observation}
        raw = observation.get('content') if isinstance(observation, dict) else None
        try:
            result = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            result = {'status': 'ok', 'output': raw}
        yield 'model', None
        # Traces hold one call per step; if a step ever has several, they share its observation.
        for call in calls:
            yield 'tool', (call.get('function_name', ''), call.get('arguments') or {}, result or {'status': 'ok'})
