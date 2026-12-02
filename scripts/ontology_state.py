"""Ontological structured state for the frozen-model H1 variant (agents/ontology).

The baseline sends the model its raw transcript: the task prompt and every tool call and
result so far. This plugin replaces that transcript, before every model call, with

  1. the original task prompt (unchanged),
  2. one <agent_state> message holding the paper's five fields, tagged for the model as
     <task>, <code_viewed>, <related_code>, <changes_and_tests> and <actions_so_far>:
       f_task        the issue: title, identifiers and file paths it mentions
       f_semantic    code the agent has looked at, with its edits applied, newest first,
                     plus its latest searches
       f_structural  code entities around that code, from the task's dependency graph
       f_dynamic     how the repository has changed: each edit as a diff hunk, new files,
                     failed edits, the last test run, the last other command, the patch
       f_history     every action so far, compactly, and the tool call budget
  3. the last few raw turns, so the model can act on the latest tool output.

Each field has its own share of a token budget (state.yaml: state_tokens), so no field is
cut off by another. Within a field the newest items win. When the recent raw turns are
large, the budget shrinks so the whole request stays under the request limit and leaves
room for the output tokens.

The flat format (state.yaml: representation: ontology_flat) renders exactly the same
selected items as plain text in the order they happened, without the five sections. It
separates "better structure" from "different information" for H1.

Version 1 (the first queued runs) kept only file names and line ranges in f_semantic, the
number of edits per file in f_dynamic, and cut the whole state at 9,000 characters.

The system prompt, tools, budgets and sampling stay the same as the baseline, so the state
representation is the only difference. Each state is also written to
<part>/ontology/<task>.jsonl so the paper can show what the model saw.
"""
from __future__ import annotations

import ast
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

STATE_VERSION = 2
FORMATS = ('structured', 'flat')
DEFAULT_STATE_TOKENS = 10000
# The request (system prompt, tools, task prompt, state, recent turns) must leave room for
# the output in vLLM's context. run_eval.py passes the limit from --max-model-len and the
# agent's max_output_tokens; this default is for a 65,536-token context and 8,192 output
# tokens, less a 512-token margin. The state shrinks to fit when the recent turns are large.
DEFAULT_REQUEST_TOKENS = 65536 - 8192 - 512
TOOLS_TOKENS = 2000  # the nine tool declarations, about 5,600 characters
MIN_STATE_TOKENS = 1500
FLOOR_STATE_TOKENS = 300  # the state can shrink this far before another raw turn is dropped
CHARS_PER_TOKEN = 3.5  # conservative for code; the model's tokenizer isn't loaded here
# Each field's share of the budget. f_semantic gets whatever the others don't use.
SHARES = {'f_task': 0.06, 'f_structural': 0.10, 'f_dynamic': 0.24, 'f_history': 0.12}
FIELDS = ('f_task', 'f_semantic', 'f_structural', 'f_dynamic', 'f_history')
# The tags the model sees. The paper's field names mean nothing to a frozen model, so each
# section is named for what it holds, and GUIDE says what each one contains.
LABELS = {'f_task': 'task', 'f_semantic': 'code_viewed', 'f_structural': 'related_code',
          'f_dynamic': 'changes_and_tests', 'f_history': 'actions_so_far'}
GUIDE = ('Sections: <task> the issue to fix; <code_viewed> code you have read, newest first, with your '
         'edits applied; <related_code> code connected to it in the dependency graph; <changes_and_tests> '
         'your edits, test runs and whether a patch was submitted; <actions_so_far> each tool call with '
         'its result, and your tool call budget.')
MAX_VIEW_CHARS = 6000
MAX_HUNK_CHARS = 1500
SEARCHES_SHOWN = 3
FILE_TOOLS = ('read_file', 'edit_file', 'write_file')
IDENT = re.compile(r'`([A-Za-z_][\w.]*)`|\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+|[a-z]+(?:_[a-z0-9]+)+)\b')
PATH = re.compile(r'\b[\w./-]+\.py\b')
LEADING_CD = re.compile(r'^\s*cd\s+\S+\s*&&\s*')
TEST_CMD = re.compile(r'\b(pytest|py\.test|tox|nox)\b|python3?\s+(-m\s+(pytest|unittest)\b|\S*test\S*\.py\b)')
VIEW_CMD = re.compile(r'^\s*(cat|head|tail|nl|sed\s+-n|awk|less|more)\b')
SEARCH_CMD = re.compile(r'^\s*(grep|egrep|rg|ag|find|ls|tree|git\s+grep|git\s+ls-files)\b')
DIFF_CMD = re.compile(r'^\s*git\s+(diff|status)\b')
NOTE = ('Older raw tool outputs are replaced by this summary; code you viewed is kept here with '
        'your edits applied. The most recent turns follow it verbatim.')


def _short(text: Any, limit: int) -> str:
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + '…'


def _tail(text: str, lines: int, width: int = 160) -> str:
    kept = [line[:width] for line in str(text).strip().splitlines()[-lines:]]
    return '\n'.join(kept)


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = max(0, limit // 2 - 30)
    return text[:half] + f'\n… ({len(text) - 2 * half} characters omitted) …\n' + text[-half:]


def _module(path: str) -> str:
    path = path.removeprefix('/workspace/').removeprefix('./')
    if not path.endswith('.py'):
        return ''
    module = path[:-3].replace('/', '.')
    return module.removesuffix('.__init__')


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _details(result: dict) -> dict:
    """Command details, which traces store as a string."""
    details = result.get('details') or {}
    if isinstance(details, str):
        try:
            details = ast.literal_eval(details)
        except (ValueError, SyntaxError):
            details = {}
    return details if isinstance(details, dict) else {}


def _output(result: dict) -> str:
    details = _details(result)
    parts = [str(result.get(k) or details.get(k) or '') for k in ('stdout', 'stderr', 'output')]
    text = '\n'.join(p for p in parts if p).strip()
    return text or str(result.get('error_message') or '')


class CodeGraph:
    """The task's dependency graph: dotted entity names and `calls` edges."""

    def __init__(self, path: Path | None) -> None:
        self.nodes: set[str] = set()
        self.out_edges: dict[str, list[str]] = {}
        self.in_edges: dict[str, list[str]] = {}
        if path and path.exists():
            data = json.loads(path.read_text(encoding='utf-8'))
            self.nodes = {n['name'] for n in data.get('nodes', [])}
            for edge in data.get('edges', []):
                self.out_edges.setdefault(edge['source'], []).append(edge['target'])
                self.in_edges.setdefault(edge['target'], []).append(edge['source'])
        self.by_last: dict[str, list[str]] = {}
        for name in self.nodes:
            self.by_last.setdefault(name.rsplit('.', 1)[-1], []).append(name)

    def module_for(self, path: str) -> str:
        """The graph's module name for a file. Graphs drop a leading src/ (requests, httpx)."""
        module = _module(path)
        if module.startswith('src.') and self.nodes and not any(n.startswith(module + '.') for n in self.nodes):
            module = module.removeprefix('src.')
        return module

    def defined_in(self, module: str, limit: int) -> list[str]:
        depth = module.count('.') + 1
        names = sorted(n for n in self.nodes if n.startswith(module + '.') and n.count('.') == depth)
        return names[:limit]

    def cross_module(self, module: str, limit: int) -> list[str]:
        """Call links between this module and non-test code elsewhere.

        The benchmark's graphs store each `calls` edge in both directions, so direction
        isn't reliable: report each linked pair once.
        """
        inside = [n for n in self.nodes if n == module or n.startswith(module + '.')]
        links = Counter()
        for name in inside:
            for other in self.in_edges.get(name, []) + self.out_edges.get(name, []):
                if other.startswith(module + '.') or other.startswith(('tests.', 'test_')):
                    continue
                links[f'{name.rsplit(".", 1)[-1]} <-> {other}'] += 1
        return [k for k, _ in links.most_common(limit)]

    def match(self, identifier: str, limit: int = 3) -> list[str]:
        if identifier in self.nodes:
            return [identifier]
        found = self.by_last.get(identifier.rsplit('.', 1)[-1], [])
        return sorted(found)[:limit] if 0 < len(found) <= limit else []


@dataclass
class Item:
    """One piece of the state. Both formats render the same items with the same text."""
    step: int
    text: str
    keep: bool = False  # always shown, whatever the budget


@dataclass
class View:
    step: int
    path: str
    start: int
    end: int
    text: str
    edited: bool = False
    shifted: bool = False


class OntologyState:
    """Everything the agent has done in one task, kept as the five ontology fields."""

    def __init__(self, problem: str, graph: CodeGraph, max_tool_calls: int,
                 max_tokens: int = DEFAULT_STATE_TOKENS) -> None:
        self.problem = problem
        self.graph = graph
        self.max_tool_calls = max_tool_calls
        self.max_tokens = max_tokens
        self.step = 0
        self.actions: list[tuple[int, str]] = []
        self.views: list[View] = []                      # code the agent has seen, newest last
        self.command_views: dict[str, Item] = {}         # cat/head/sed output, by command
        self.searches: dict[str, Item] = {}              # grep/find output, by command
        self.search_hits: Counter = Counter()            # files that appeared in command output
        self.edits: list[tuple[int, str, bool, str]] = []  # (step, file, succeeded, hunk or error)
        self.written: dict[str, tuple[int, str]] = {}     # files created with write_file -> (step, content)
        self.tests: list[tuple[int, str, str, str]] = []  # (step, command, status, output tail)
        self.commands: list[tuple[int, str, str, str]] = []
        self.repo_diff: Item | None = None
        self.submission: dict | None = None
        self.focus: dict[str, int] = {}                  # modules touched -> last step

    def _touch(self, path: str) -> None:
        module = self.graph.module_for(path)
        if module:
            self.focus.pop(module, None)
            self.focus[module] = self.step

    def _view(self, new: View) -> None:
        """Keep the newest view of each region. A view replaces older ones it overlaps."""
        self.views = [v for v in self.views
                      if not (v.path == new.path and v.start <= new.end and new.start <= v.end)]
        self.views.append(new)

    def record(self, tool: str, args: dict, result: Any) -> None:
        self.step += 1
        step = self.step
        result = result if isinstance(result, dict) else {'status': 'ok', 'output': result}
        ok = result.get('status') != 'error'
        details = _details(result)
        exit_code = result.get('exit_code', details.get('exit_code'))
        error = _short(result.get('error_message') or result.get('error') or _tail(_output(result), 2)
                       or f'exit {exit_code if exit_code is not None else "?"}', 90)
        path = str(args.get('filepath') or result.get('filepath') or '').removeprefix('/workspace/').removeprefix('./')
        if tool == 'read_file' and path:
            start, end = args.get('start_line'), args.get('end_line')
            target = f'{path}:{start or 1}-{end or "end"}' if (start or end) else f'{path}:all'
            if ok:
                text = str(result.get('content') or '')
                first = _int(result.get('start_line'), _int(start, 1))
                last = _int(result.get('end_line'), first + text.count('\n'))
                self._view(View(step, path, first, last, text))
            self._touch(path)
        elif tool in ('edit_file', 'write_file') and path:
            if tool == 'write_file' and ok:
                content = str(args.get('content', ''))
                self.written[path] = (step, content)
                self._view(View(step, path, 1, content.count('\n') + 1, content, edited=True))
                self.edits.append((step, path, True, f'wrote {content.count(chr(10)) + 1} lines'))
            elif tool == 'edit_file' and ok:
                old, new = str(args.get('old_string', '')), str(args.get('new_string', ''))
                for view in self.views:
                    if view.path != path:
                        continue
                    if old and old in view.text:
                        count = -1 if args.get('allow_multiple') else 1
                        view.text = view.text.replace(old, new, count)
                        view.edited = True
                    elif old.count('\n') != new.count('\n'):
                        view.shifted = True  # the edit was elsewhere and moved line numbers
                hunk = str(result.get('diff') or '') or f'- {old}\n+ {new}'
                self.edits.append((step, path, True, _clip(hunk, MAX_HUNK_CHARS)))
            else:
                self.edits.append((step, path, False, error))
            self._touch(path)
            target = path
        elif tool == 'run_command':
            command = LEADING_CD.sub('', str(args.get('command', ''))).strip()
            output = _output(result)
            for hit in PATH.findall(output):
                self.search_hits[hit.removeprefix('./')] += 1
            status = str(exit_code if exit_code is not None else result.get('status', ''))
            if TEST_CMD.search(command):
                self.tests.append((step, command, status, _tail(output, 20)))
            elif DIFF_CMD.match(command):
                self.repo_diff = Item(step, f'$ {_short(command, 120)}\n{_clip(output, 3000)}')
            elif VIEW_CMD.match(command) and ok:
                self.command_views.pop(command, None)
                self.command_views[command] = Item(step, f'$ {_short(command, 160)}\n{_clip(output, MAX_VIEW_CHARS)}')
            elif SEARCH_CMD.match(command):
                self.searches.pop(command, None)
                self.searches[command] = Item(step, f'$ {_short(command, 160)} (status {status})\n{_clip(output, 1200)}')
            else:
                self.commands.append((step, command, status, _tail(output, 12)))
            target = _short(command, 70)
        elif tool == 'submit_patch':
            self.submission = {k: result.get(k) for k in ('patch_size', 'files_changed')}
            target = ''
        else:
            target = _short(json.dumps(args, default=str), 70) if args else ''
        mark = 'ok' if ok else f'ERROR {error}'
        self.actions.append((step, f'{tool} {target} -> {mark}'.replace('  ', ' ')))

    # Each field returns its items, most important first. Items marked keep are always shown.

    def _task(self) -> list[Item]:
        lines = [line.strip() for line in self.problem.strip().splitlines() if line.strip()]
        title = _short(lines[0] if lines else '', 200)
        idents = []
        for a, b in IDENT.findall(self.problem):
            token = a or b
            if token not in idents and len(token) > 3:
                idents.append(token)
        paths = sorted(set(PATH.findall(self.problem)))[:8]
        out = [f'title: {title}']
        if idents:
            out.append('identifiers: ' + ', '.join(idents[:15]))
        if paths:
            out.append('files mentioned: ' + ', '.join(paths))
        return [Item(0, '\n'.join(out), keep=True)]

    def _semantic(self) -> list[Item]:
        items = []
        for v in self.views:
            flags = (' (includes your edits)' if v.edited else '') + \
                    (' (line numbers may have shifted after an edit)' if v.shifted else '')
            items.append(Item(v.step, f'{v.path} lines {v.start}-{v.end}{flags}:\n{_clip(v.text, MAX_VIEW_CHARS)}'))
        items += self.command_views.values()
        items += list(self.searches.values())[-SEARCHES_SHOWN:]
        items.sort(key=lambda i: i.step, reverse=True)
        opened = {v.path for v in self.views}
        hits = [f'{p} ({n})' for p, n in self.search_hits.most_common(8) if p not in opened]
        if hits:
            items.append(Item(self.step, 'seen in search output, not opened: ' + ', '.join(hits)))
        if not items:
            items.append(Item(0, 'nothing examined yet', keep=True))
        return items

    def _structural(self) -> list[Item]:
        if not self.graph.nodes:
            return [Item(0, 'no dependency graph for this repository', keep=True)]
        items = []
        linked = []
        for a, b in IDENT.findall(self.problem):
            for name in self.graph.match(a or b):
                if name not in linked:
                    linked.append(name)
        if linked:
            items.append(Item(0, 'entities named in the issue: ' + ', '.join(linked[:10])))
        for module, step in list(reversed(self.focus.items()))[:3]:
            defined = self.graph.defined_in(module, 12)
            if not defined:
                continue
            lines = [f'module {module}', '  defines: ' + ', '.join(n.rsplit('.', 1)[-1] for n in defined)]
            links = self.graph.cross_module(module, 8)
            if links:
                lines.append('  call links to other modules: ' + '; '.join(links))
            items.append(Item(step, '\n'.join(lines)))
        return items or [Item(0, 'no graph entities linked yet', keep=True)]

    def _dynamic(self) -> list[Item]:
        items = []
        changed = Counter(p for _, p, ok, _ in self.edits if ok)
        failed = Counter(p for _, p, ok, _ in self.edits if not ok)
        summary = []
        if changed:
            summary.append('files changed: ' + ', '.join(f'{p} ({n} edits)' for p, n in changed.items()))
        if failed:
            last = next(note for _, p, ok, note in reversed(self.edits) if not ok)
            summary.append('failed edits: ' + ', '.join(f'{p} ({n})' for p, n in failed.items()) + f'; last error: {last}')
        scratch = [p for p in self.written if not _module(p) or '/' not in p]
        if scratch:
            summary.append('new files (part of the patch unless deleted): ' + ', '.join(scratch))
        summary.append(f'patch submitted: {self.submission}' if self.submission else 'patch submitted: no')
        items.append(Item(self.step, '\n'.join(summary), keep=True))
        if self.tests:
            step, command, status, tail = self.tests[-1]
            text = f'last test run: {_short(command, 160)} (status {status})'
            items.append(Item(step, text + ('\n  output tail:\n' + '\n'.join('    ' + l for l in tail.splitlines()) if tail else ''), keep=True))
        if self.commands:
            step, command, status, tail = self.commands[-1]
            text = f'last other command: {_short(command, 160)} (status {status})'
            items.append(Item(step, text + ('\n' + '\n'.join('    ' + l for l in tail.splitlines()[-8:]) if tail else '')))
        # Each successful edit as a diff hunk, newest first.
        for step, path, ok, hunk in reversed(self.edits):
            if ok and path not in self.written:
                items.append(Item(step, f'edit to {path}:\n{hunk}'))
        for path, (step, content) in reversed(self.written.items()):
            head = '\n'.join(content.splitlines()[:15])
            items.append(Item(step, f'new file {path} (first lines):\n{head}'))
        if self.repo_diff:
            items.append(self.repo_diff)
        return items

    def _history(self) -> list[Item]:
        used = len(self.actions)
        items = [Item(self.step, f'tool calls used: {used} of {self.max_tool_calls}', keep=True)]
        repeats = [f'{a} x{n}' for a, n in Counter(a for _, a in self.actions).items() if n >= 3]
        if repeats:
            items.append(Item(self.step, 'repeated actions: ' + '; '.join(repeats[:5]), keep=True))
        items += [Item(step, f'{step}. {a}') for step, a in reversed(self.actions)]
        return items

    def select(self, max_tokens: int | None = None) -> dict[str, list[Item]]:
        """Choose what fits each field's share of the budget. Both formats use this."""
        budget = int((max_tokens or self.max_tokens) * CHARS_PER_TOKEN) - len(NOTE) - len(GUIDE) - 200
        fields = {'f_task': self._task(), 'f_semantic': self._semantic(), 'f_structural': self._structural(),
                  'f_dynamic': self._dynamic(), 'f_history': self._history()}
        chosen, used = {}, 0
        for name in ('f_task', 'f_dynamic', 'f_history', 'f_structural'):
            chosen[name], size = _fit(fields[name], int(budget * SHARES[name]))
            used += size
        chosen['f_semantic'], _ = _fit(fields['f_semantic'], max(0, budget - used))
        history = chosen['f_history']
        omitted = len(self.actions) - sum(1 for i in history if not i.keep)
        if omitted:
            history.append(Item(0, f'({omitted} earlier actions omitted)'))
        # History reads oldest first.
        chosen['f_history'] = [i for i in history if i.keep] + sorted((i for i in history if not i.keep), key=lambda i: i.step)
        return {name: chosen[name] for name in FIELDS}

    def render(self, fmt: str = 'structured', max_tokens: int | None = None) -> str:
        if fmt not in FORMATS:
            raise ValueError(f'Unknown state format {fmt!r}; use one of {FORMATS}')
        chosen = self.select(max_tokens)
        if fmt == 'structured':
            body = '\n'.join(f'<{LABELS[name]}>\n' + '\n'.join(i.text for i in items) + f'\n</{LABELS[name]}>'
                             for name, items in chosen.items())
            return (f'<agent_state>\nStructured summary of your work so far on this task. {NOTE}\n{GUIDE}\n'
                    f'{body}\n</agent_state>')
        # Flat: the same items in the order they happened, without the five sections.
        items = sorted((i for items in chosen.values() for i in items), key=lambda i: i.step)
        return f'Summary of your work so far on this task, in the order it happened. {NOTE}\n\n' + \
            '\n\n'.join(i.text for i in items)


def _fit(items: list[Item], cap: int) -> tuple[list[Item], int]:
    """Kept items first, then others in order until the cap. The first item that doesn't fit
    is shortened if there's room for a useful part of it."""
    picked = [i for i in items if i.keep]
    used = sum(len(i.text) + 1 for i in picked)
    for item in items:
        if item.keep:
            continue
        size = len(item.text) + 1
        if used + size > cap:
            room = cap - used
            if room > 600:
                picked.append(Item(item.step, _clip(item.text, room - 60)))
                used = cap
            break
        picked.append(item)
        used += size
    return picked, used


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + 1


def content_chars(contents: list) -> int:
    """Characters of text, thoughts, tool calls and tool results in a list of contents."""
    total = 0
    for content in contents:
        for part in content.parts or []:
            total += len(part.text or '')
            if part.function_call:
                total += len(json.dumps(part.function_call.args or {}, default=str)) + 40
            if part.function_response:
                total += len(json.dumps(part.function_response.response or {}, default=str)) + 40
    return total


def content_text(contents: list) -> str:
    """The text the model reads from a list of contents, for counting its tokens."""
    pieces = []
    for content in contents:
        for part in content.parts or []:
            pieces.append(part.text or '')
            if part.function_call:
                pieces.append(f'{part.function_call.name}{json.dumps(part.function_call.args or {}, default=str)}')
            if part.function_response:
                pieces.append(json.dumps(part.function_response.response or {}, default=str))
    return '\n'.join(pieces)


def fit_request(state: 'OntologyState', fmt: str, count, fixed_tokens: int, chunks: list[str],
                max_request: int) -> tuple[str, int, int, int]:
    """Render the state so the whole request fits, counting with `count`.

    `chunks` are the recent raw turns, oldest first, each a model turn with its tool results.
    The oldest are dropped while they'd leave the state less than MIN_STATE_TOKENS, then the
    state shrinks until the counted total fits, down to FLOOR_STATE_TOKENS; if it still doesn't
    fit, another raw turn is dropped. The latest turn is always kept. Character estimates
    alone aren't enough: terminal output with escape codes or box drawing can take a token
    for every 1-2 characters. Returns (state text, chunks kept, state budget, request tokens).
    """
    sizes = [count(chunk) for chunk in chunks]
    for keep in range(len(chunks), 0 if chunks else -1, -1):
        raw = sum(sizes[len(sizes) - keep:]) if keep else 0
        room = max_request - fixed_tokens - raw
        if room < MIN_STATE_TOKENS and keep > 1:
            continue
        budget = max(FLOOR_STATE_TOKENS, min(state.max_tokens, room))
        text = state.render(fmt, budget)
        total = fixed_tokens + raw + count(text)
        for _ in range(8):
            if total <= max_request or budget <= FLOOR_STATE_TOKENS:
                break
            budget = max(FLOOR_STATE_TOKENS, int(budget * room / max(1, total - fixed_tokens - raw) * 0.95))
            text = state.render(fmt, budget)
            total = fixed_tokens + raw + count(text)
        if total <= max_request or keep <= 1:
            return text, keep, budget, total
    return text, keep, budget, total


def chunk_turns(contents: list) -> list[list]:
    """Split recent turns into chunks that each start at a model turn."""
    chunks: list[list] = []
    for content in contents:
        if content.role == 'model' or not chunks:
            chunks.append([])
        chunks[-1].append(content)
    return chunks


def state_budget(max_state: int, max_request: int, other_chars: int) -> int:
    """The state's token budget once everything else in the request is counted."""
    room = max_request - TOOLS_TOKENS - estimate_tokens('x' * other_chars)
    return max(MIN_STATE_TOKENS, min(max_state, room))


def recent_turns(contents: list, keep: int) -> list:
    """The last `keep` contents, starting at a model turn so tool calls keep their results."""
    if keep <= 0 or not contents:
        return []
    start = max(0, len(contents) - keep)
    while start < len(contents) and contents[start].role != 'model':
        start += 1
    return list(contents[start:])


class OntologyStatePlugin(BasePlugin):
    """Rebuild every model request from the task prompt, the ontology state and recent turns."""

    def __init__(self, *, task_id: str, problem: str, graph: CodeGraph, max_tool_calls: int,
                 keep_turns: int, log_path: Path | None, fmt: str = 'structured',
                 max_tokens: int = DEFAULT_STATE_TOKENS, max_request_tokens: int = DEFAULT_REQUEST_TOKENS,
                 count_tokens=None) -> None:
        super().__init__(name='ontology_state')
        # Gemma's tokenizer when run_eval.py has the weights, otherwise the character estimate.
        self.count = count_tokens or estimate_tokens
        self.counter = 'gemma' if count_tokens else 'estimate'
        if fmt not in FORMATS:
            raise ValueError(f'Unknown state format {fmt!r}; use one of {FORMATS}')
        self.task_id = task_id
        self.state = OntologyState(problem, graph, max_tool_calls, max_tokens)
        self.keep_turns = keep_turns
        self.log_path = log_path
        self.fmt = fmt
        self.max_request_tokens = max_request_tokens
        self.prompt: types.Content | None = None
        self.calls = 0

    async def on_user_message_callback(self, *, invocation_context, user_message):
        if self.prompt is None:
            self.prompt = user_message
        return None

    async def after_tool_callback(self, *, tool, tool_args, tool_context, result):
        self.state.record(getattr(tool, 'name', str(tool)), dict(tool_args or {}), result)
        return None

    async def on_tool_error_callback(self, *, tool, tool_args, tool_context, error):
        self.state.record(getattr(tool, 'name', str(tool)), dict(tool_args or {}),
                          {'status': 'error', 'error': f'{type(error).__name__}: {error}'})
        return None

    async def before_model_callback(self, *, callback_context, llm_request):
        contents = list(llm_request.contents)
        if self.prompt is None and contents:
            self.prompt = contents[0]
        system = llm_request.config.system_instruction if llm_request.config else None
        chunks = chunk_turns(recent_turns(contents[1:], self.keep_turns))
        fixed = TOOLS_TOKENS + self.count(str(system or '')) + self.count(content_text([self.prompt]))
        state, keep, budget, request_tokens = fit_request(
            self.state, self.fmt, self.count, fixed, [content_text(c) for c in chunks], self.max_request_tokens)
        tail = [content for chunk in chunks[len(chunks) - keep:] for content in chunk]
        # The state joins the prompt's user turn, so turns still alternate user/model.
        first = types.Content(role='user', parts=[*(self.prompt.parts or []), types.Part(text=state)])
        llm_request.contents = [first, *tail]
        self.calls += 1
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'call': self.calls, 'version': STATE_VERSION, 'format': self.fmt,
                                    'raw_contents': len(contents), 'sent_contents': len(llm_request.contents),
                                    'raw_chunks_kept': keep, 'raw_chunks': len(chunks), 'state_budget': budget,
                                    'request_tokens': request_tokens, 'request_limit': self.max_request_tokens,
                                    'token_counter': self.counter,
                                    'state': state}) + '\n')
        return None


def install(*, data_dir: Path, part_dir: Path, current_task, max_tool_calls: int, keep_turns: int,
            fmt: str = 'structured', max_tokens: int = DEFAULT_STATE_TOKENS,
            max_request_tokens: int = DEFAULT_REQUEST_TOKENS, tokenizer_path: Path | None = None) -> None:
    """Give every task's ADK App its own OntologyStatePlugin."""
    from google.adk.apps.app import App
    from swegemma.harness import agent_runner

    count_tokens = None
    if tokenizer_path and (Path(tokenizer_path) / 'tokenizer.json').exists():
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))

        def count_tokens(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False))

    tasks = {}
    with open(data_dir / 'tasks.jsonl', encoding='utf-8') as f:
        for line in f:
            task = json.loads(line)
            tasks[task['instance_id']] = task

    def app_with_state(**kwargs):
        task_id = current_task.get()
        task = tasks[task_id]
        graph_path = next(iter(sorted((data_dir / 'graphs').glob(f'*_{task["base_commit"]}.json'))), None)
        plugin = OntologyStatePlugin(
            task_id=task_id,
            problem=task['problem_statement'],
            graph=CodeGraph(graph_path),
            max_tool_calls=max_tool_calls,
            keep_turns=keep_turns,
            log_path=part_dir / 'ontology' / f'{task_id}.jsonl',
            fmt=fmt,
            max_tokens=max_tokens,
            max_request_tokens=max_request_tokens,
            count_tokens=count_tokens,
        )
        # First, because a plugin that returns a value stops later plugins' callbacks
        # (the harness's ToolErrorPlugin does this for tool errors). Ours always returns None.
        kwargs['plugins'] = [plugin, *kwargs.get('plugins', [])]
        return App(**kwargs)

    agent_runner.App = app_with_state
