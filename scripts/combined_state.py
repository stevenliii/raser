"""Exp. 5: the combined state. Ontological fields in, learned fusion over them, one state out.

Before every model call, as in Exp. 3 (scripts/ontology_state.py), the raw transcript is
replaced by the task prompt, one <agent_state> block and the last few raw turns. The block
holds Exp. 3's five fields unchanged, plus a sixth section chosen by Exp. 4's fusion encoder:

  1. The tool calls are projected into the ontology fields (OntologyState.record).
  2. Each field's items become the encoder's context inputs, one context type per field
     (learned_fusion.ONTOLOGY_TYPES), instead of Exp. 4's task/code/history/observation:
       f_task        the issue (in chunks, as Exp. 4 embeds it) and the field's summary line
       f_semantic    code viewed, with edits applied, and the latest searches (newest 4)
       f_structural  graph entities around that code (3)
       f_dynamic     edits, tests and patch status (3)
       f_history     the budget line and the newest actions (8)
  3. The encoder cross-attends from those items to candidate code entities from the task's
     code index (the same pool and flags as Exp. 4) and scores each one.
  4. The top-k entities go into the state as <selected_code>, inside <agent_state>.

The state, the block and the recent turns are fitted together with Gemma's tokenizer, using
Exp. 3's fit_request: the ontology fields shrink first; entities are dropped only if the
request still doesn't fit. Every call is logged to <part>/combined/<task>.jsonl with Exp. 3's
fields (the state text, request size) and Exp. 4's (context, pool, flags, selection), so the
GRPO stage in train_fusion.py can read it.

The plugin never raises. A failure in selection leaves the call with Exp. 3's state and no
<selected_code>; any other failure leaves the request unchanged. Both are logged as errors,
and check_fusion_smoke.py --state combined fails on them.
"""
from __future__ import annotations

import asyncio
import copy
import json
import time
import traceback
import zlib
from pathlib import Path
from typing import Any

import torch

import fusion_state as fs
import ontology_state as ont
from learned_fusion import ONTOLOGY_TYPES, FusionEncoder

STATE_VERSION = 1
FORMAT = 'structured'
SECTION = 'selected_code'
# Items per field on the encoder's context side, newest first (kept items always included).
FIELD_ITEMS = {'f_task': 1, 'f_semantic': 4, 'f_structural': 3, 'f_dynamic': 3, 'f_history': 8}
GUIDE = (f' <{SECTION}> code entities a learned selector ranks as most relevant to your current step, '
         'taken from the whole repository; they may include code you have not opened yet.')


# --------------------------------------------------------------------------- encoder inputs

def context_items(problem: str, fields: dict[str, list[ont.Item]]) -> list[tuple[str, str]]:
    """(field, text) items for the encoder's query side, in field order."""
    items = []
    problem = problem.strip()
    for i in range(0, min(len(problem), fs.TASK_CHUNK_CHARS * fs.TASK_CHUNKS), fs.TASK_CHUNK_CHARS):
        items.append(('f_task', problem[i:i + fs.TASK_CHUNK_CHARS]))
    for name in ont.FIELDS:
        chosen = fields.get(name, [])
        kept = [i for i in chosen if i.keep]
        rest = sorted((i for i in chosen if not i.keep), key=lambda i: i.step, reverse=True)
        for item in (kept + rest)[:max(FIELD_ITEMS[name], len(kept))]:
            items.append((name, item.text[:fs.CONTEXT_ITEM_CHARS]))
    return items or [('f_task', '(empty issue)')]


def featurize(embedder, problem: str, ontology: ont.OntologyState, rec: fs.Recorder, index: fs.CodeIndex,
              types: tuple[str, ...] = ONTOLOGY_TYPES) -> fs.Features:
    """The encoder's inputs for one model call. The fields are read at the full state budget;
    the model may see them shortened when the request is large."""
    items = context_items(problem, ontology.select())
    emb = embedder([t for _, t in items], keep_tail=False)
    kinds = torch.tensor([types.index(k) for k, _ in items], dtype=torch.long)
    weights = torch.where(kinds == types.index('f_task'), 2.0, 1.0)[:, None]  # the issue counts double
    query = (torch.nn.functional.normalize(emb, dim=1) * weights).sum(0)
    pool, flags = fs.candidate_pool(index, query, rec, fs.issue_names(problem))
    return fs.Features(items, emb, kinds, pool,
                       torch.tensor(flags, dtype=torch.float32).reshape(-1, len(fs.CANDIDATE_FLAGS)))


class Tracker:
    """Both records of one task: the ontology fields and the fusion pool's recorder."""

    def __init__(self, problem: str, graph: ont.CodeGraph, max_tool_calls: int,
                 state_tokens: int = ont.DEFAULT_STATE_TOKENS):
        self.ontology = ont.OntologyState(problem, graph, max_tool_calls, state_tokens)
        self.rec = fs.Recorder()

    def record(self, tool: str, args: dict, result: Any) -> None:
        self.ontology.record(tool, args, result)
        self.rec.record(tool, args, result)

    def snapshot(self) -> 'Tracker':
        """A copy for training, sharing the (read-only) graph."""
        graph = self.ontology.graph
        return copy.deepcopy(self, memo={id(graph): graph})


def graph_from_index(index: fs.CodeIndex) -> ont.CodeGraph:
    """A dependency graph built from the code index's entities and edges, for SWE-Gym tasks,
    which have no benchmark graph. Used only in training (see graph_for)."""
    graph = ont.CodeGraph(None)
    graph.nodes = set(index.names)
    for i, name in enumerate(index.names):
        for j in index.neighbors[i]:
            graph.out_edges.setdefault(name, []).append(index.names[j])
            graph.in_edges.setdefault(index.names[j], []).append(name)
    graph.by_last = {}
    for name in graph.nodes:
        graph.by_last.setdefault(name.rsplit('.', 1)[-1], []).append(name)
    return graph


def graph_for(data_dir: Path, task: dict, index: fs.CodeIndex | None = None, fallback: bool = False) -> ont.CodeGraph:
    """The benchmark graph, found exactly as Exp. 3 finds it. With fallback (training only),
    a task without one gets a graph built from its code index, so f_structural isn't always
    empty in training. Evaluation never falls back, so its f_structural matches Exp. 3's."""
    path = next(iter(sorted((Path(data_dir) / 'graphs').glob(f'*_{task.get("base_commit", "")}.json'))), None)
    if path is None and fallback and index is not None:
        return graph_from_index(index)
    return ont.CodeGraph(path)


def add_block(state: str, block: str) -> str:
    """Put the encoder's selection inside <agent_state>, after the five fields."""
    if not block:
        return state
    section = block.replace('<repository_context>', f'<{SECTION}>', 1).replace(
        '</repository_context>', f'</{SECTION}>', 1)
    state = state.replace(ont.GUIDE, ont.GUIDE + GUIDE, 1)
    head, sep, tail = state.rpartition('</agent_state>')
    return f'{head}{section}\n{sep}{tail}' if sep else f'{state}\n{section}'


class _WithBlock:
    """What fit_request renders: the ontology state with the block added."""

    def __init__(self, state: ont.OntologyState, block: str):
        self.state, self.block, self.max_tokens = state, block, state.max_tokens

    def render(self, fmt: str = FORMAT, max_tokens: int | None = None) -> str:
        return add_block(self.state.render(fmt, max_tokens), self.block)


# --------------------------------------------------------------------------- plugin

class CombinedStatePlugin(fs.BasePlugin):
    """Rebuild every model request from the prompt, the combined state and recent turns."""

    def __init__(self, *, task_id: str, problem: str, graph: ont.CodeGraph, max_tool_calls: int, keep_turns: int,
                 policy: fs.FusionPolicy, log_path: Path | None, state_tokens: int = ont.DEFAULT_STATE_TOKENS,
                 max_request_tokens: int = ont.DEFAULT_REQUEST_TOKENS, seed: int = 0,
                 index: fs.CodeIndex | None = None, index_dir: Path | None = None):
        super().__init__(name='combined_state')
        self.task_id, self.problem, self.policy = task_id, problem, policy
        self.tracker = Tracker(problem, graph, max_tool_calls, state_tokens)
        self.keep_turns, self.max_request_tokens = keep_turns, max_request_tokens
        self._index, self.index_dir = index, index_dir
        self.log_path = log_path
        self.prompt = None
        self.calls = 0
        self.errors = 0
        self.generator = torch.Generator().manual_seed(zlib.crc32(f'{seed}:{task_id}'.encode()))

    @property
    def index(self) -> fs.CodeIndex:
        return self._index if self._index is not None else fs.load_index(self.index_dir, self.task_id)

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
        name, args = getattr(tool, 'name', str(tool)), dict(tool_args or {})
        for target, where in ((self.tracker.ontology, 'record ontology'), (self.tracker.rec, 'record fusion')):
            try:
                target.record(name, args, result)
            except Exception:  # noqa: BLE001
                self._error(where)

    async def on_user_message_callback(self, *, invocation_context, user_message):
        if self.prompt is None:
            self.prompt = user_message
        return None

    async def after_tool_callback(self, *, tool, tool_args, tool_context, result):
        self._record(tool, tool_args, result)
        return None

    async def on_tool_error_callback(self, *, tool, tool_args, tool_context, error):
        self._record(tool, tool_args, {'status': 'error', 'error': f'{type(error).__name__}: {error}'})
        return None

    def _select(self, index: fs.CodeIndex) -> tuple[fs.Features | None, list[int], list[int]]:
        """Encoder selection; on failure, none (the call keeps Exp. 3's state)."""
        policy = self.policy
        try:
            with torch.no_grad():
                feats = featurize(policy.embedder, self.problem, self.tracker.ontology, self.tracker.rec, index,
                                  policy.encoder.context_types)
                if not feats.pool:
                    return feats, [], []
                logits = fs.score(policy.encoder, feats, index)
                chosen = fs.choose(logits, policy.top_k, policy.mode, policy.temperature, self.generator).tolist()
            return feats, chosen, [feats.pool[p] for p in chosen]
        except Exception:  # noqa: BLE001
            self._error('select')
            return None, [], []

    def build(self, contents: list, system: Any) -> tuple[list, dict]:
        """New request contents and the log record. Holds the policy lock: the tokenizer and
        the encoder are shared by every task in the run."""
        from google.genai import types

        started = time.time()
        index = self.index
        with self.policy.lock:
            feats, chosen, ids = self._select(index)
            count = self.policy.count or ont.estimate_tokens
            chunks = ont.chunk_turns(ont.recent_turns(contents[1:], self.keep_turns))
            chunk_texts = [ont.content_text(c) for c in chunks]
            fixed = ont.TOOLS_TOKENS + count(str(system or '')) + count(ont.content_text([self.prompt]))
            shown = list(ids)
            while True:
                block = fs.render_block(index, shown, self.policy.block_chars) if shown else ''
                state, keep, budget, total = ont.fit_request(
                    _WithBlock(self.tracker.ontology, block), FORMAT, count, fixed, chunk_texts,
                    self.max_request_tokens)
                if total <= self.max_request_tokens or not shown:
                    break
                shown = shown[:-1]
        tail = [content for chunk in chunks[len(chunks) - keep:] for content in chunk]
        # The state joins the prompt's user turn, so turns still alternate user/model.
        first = types.Content(role='user', parts=[*(self.prompt.parts or []), types.Part(text=state)])
        new_contents = [first, *tail]
        record = {
            'call': self.calls, 'version': STATE_VERSION, 'mode': self.policy.mode,
            'temperature': self.policy.temperature, 'top_k': self.policy.top_k,
            'encoder_sha256': self.policy.encoder_sha,
            'context': feats.context if feats else [], 'pool': feats.pool if feats else [],
            'flags': feats.flags.int().tolist() if feats else [], 'chosen': chosen,
            'chosen_names': [index.names[i] for i in ids], 'injected': bool(block),
            'shown': len(shown) if block else 0, 'block_chars': len(block),
            'raw_contents': len(contents), 'sent_contents': len(new_contents), 'raw_chunks_kept': keep,
            'raw_chunks': len(chunks), 'state_budget': budget, 'request_tokens': total,
            'request_limit': self.max_request_tokens, 'token_counter': 'gemma' if self.policy.count else 'estimate',
            'seconds': round(time.time() - started, 3), 'state': state,
        }
        if block:
            self.tracker.rec.shown.update(shown)
        return new_contents, record

    async def before_model_callback(self, *, callback_context, llm_request):
        try:
            contents = list(llm_request.contents or [])
            if not contents or contents[-1].role == 'model':
                return None
            if self.prompt is None:
                self.prompt = contents[0]
            self.calls += 1
            system = llm_request.config.system_instruction if llm_request.config else None
            new_contents, record = await asyncio.to_thread(self.build, contents, system)
            llm_request.contents = new_contents
            self._log(record)
        except Exception:  # noqa: BLE001
            self._error('before_model')
        return None


def install(*, data_dir: Path, part_dir: Path, current_task, state: dict, encoder_path: Path, embed_model: Path,
            tokenizer_path: Path | None, seed: int | None, max_tool_calls: int) -> None:
    """Give every task's ADK App its own CombinedStatePlugin, sharing one encoder and embedder."""
    from google.adk.apps.app import App
    from swegemma.harness import agent_runner

    torch.set_num_threads(2)
    encoder, _ = FusionEncoder.load(encoder_path)
    if encoder.context_types != ONTOLOGY_TYPES:
        raise SystemExit(f'{encoder_path} was trained on context types {encoder.context_types}, not the ontology '
                         f'fields; train it with: train_fusion.py warmstart --state combined')
    embedder = fs.TokenEmbedder(embed_model)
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

    max_request = int(state.get('request_tokens', ont.DEFAULT_REQUEST_TOKENS))
    policy = fs.FusionPolicy(
        encoder, embedder, mode=state.get('selection', 'greedy'),
        temperature=float(state.get('selection_temperature', 1.0)), top_k=int(state.get('top_k', fs.DEFAULT_TOP_K)),
        block_chars=int(state.get('block_chars', fs.DEFAULT_BLOCK_CHARS)), max_request_tokens=max_request,
        count_tokens=count_tokens, encoder_sha=fs.sha256(encoder_path))
    index_dir = data_dir / state.get('index_dir', 'fusion_index')
    tasks = {}
    with open(data_dir / 'tasks.jsonl', encoding='utf-8') as f:
        for line in f:
            task = json.loads(line)
            tasks[task['instance_id']] = task

    def app_with_state(**kwargs):
        task_id = current_task.get()
        task = tasks[task_id]
        index = fs.load_index(index_dir, task_id)
        if index.embedder != embedder.name:
            raise RuntimeError(f'{task_id}: index built with {index.embedder}, running with {embedder.name}')
        plugin = CombinedStatePlugin(
            task_id=task_id, problem=task['problem_statement'], graph=graph_for(data_dir, task),
            max_tool_calls=max_tool_calls, keep_turns=int(state.get('recent_turns', 6)), policy=policy,
            log_path=part_dir / 'combined' / f'{task_id}.jsonl',
            state_tokens=int(state.get('state_tokens', ont.DEFAULT_STATE_TOKENS)), max_request_tokens=max_request,
            seed=seed or 0, index_dir=index_dir)
        # First, because a plugin that returns a value stops later plugins' callbacks.
        kwargs['plugins'] = [plugin, *kwargs.get('plugins', [])]
        return App(**kwargs)

    agent_runner.App = app_with_state

