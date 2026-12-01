"""Ontological structured state for the frozen-model H1 variant (agents/ontology).

The baseline sends the model its raw transcript: the task prompt and every tool call and
result so far. This plugin replaces that transcript, before every model call, with

  1. the original task prompt (unchanged),
  2. one <agent_state> message holding the paper's five fields,
       f_task        the issue: title, identifiers and file paths it mentions
       f_semantic    code the agent has looked at: files, line ranges, search hits
       f_structural  code entities around that code, from the task's dependency graph
       f_dynamic     how the repository has changed: edits, scratch files, tests, patch
       f_history     every action so far, compactly, and the tool call budget
  3. the last few raw turns, so the model can act on the latest tool output.

The system prompt, tools, budgets and sampling stay the same as the baseline, so the state
representation is the only difference. Each state is also written to
<part>/ontology/<task>.jsonl so the paper can show what the model saw.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

MAX_STATE_CHARS = 9000
HISTORY_SHOWN = 30
FILE_TOOLS = ('read_file', 'edit_file', 'write_file')
TEST_WORDS = ('pytest', 'unittest', 'python ', 'python3 ')
IDENT = re.compile(r'`([A-Za-z_][\w.]*)`|\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+|[a-z]+(?:_[a-z0-9]+)+)\b')
PATH = re.compile(r'\b[\w./-]+\.py\b')


def _short(text: Any, limit: int) -> str:
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + '…'


def _tail(text: str, lines: int, width: int = 160) -> str:
    kept = [line[:width] for line in str(text).strip().splitlines()[-lines:]]
    return '\n'.join(kept)


def _module(path: str) -> str:
    path = path.removeprefix('/workspace/').removeprefix('./')
    if not path.endswith('.py'):
        return ''
    module = path[:-3].replace('/', '.')
    return module.removesuffix('.__init__')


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


class OntologyState:
    """Everything the agent has done in one task, kept as the five ontology fields."""

    def __init__(self, problem: str, graph: CodeGraph, max_tool_calls: int) -> None:
        self.problem = problem
        self.graph = graph
        self.max_tool_calls = max_tool_calls
        self.actions: list[str] = []
        self.views: dict[str, list[str]] = {}       # file -> line ranges viewed, in order
        self.search_hits: Counter = Counter()        # files that appeared in grep/find output
        self.edits: list[tuple[str, bool, str]] = []  # (file, succeeded, note)
        self.written: dict[str, int] = {}            # files created with write_file -> size
        self.commands: list[tuple[str, str, str]] = []  # (command, status, output tail)
        self.submission: dict | None = None
        self.focus: list[str] = []                   # modules touched, most recent last

    def _touch(self, path: str) -> None:
        module = _module(path)
        if module:
            if module in self.focus:
                self.focus.remove(module)
            self.focus.append(module)

    def record(self, tool: str, args: dict, result: Any) -> None:
        result = result if isinstance(result, dict) else {'status': 'ok', 'output': result}
        ok = result.get('status') != 'error'
        error = _short(result.get('error_message') or result.get('error') or _tail(result.get('stderr') or '', 2)
                       or f'exit {result.get("exit_code", "?")}', 90)
        path = str(args.get('filepath') or '').removeprefix('/workspace/').removeprefix('./')
        if tool == 'read_file' and path:
            start, end = args.get('start_line'), args.get('end_line')
            span = f'{start or 1}-{end or "end"}' if (start or end) else 'all'
            self.views.setdefault(path, []).append(span)
            self._touch(path)
            target = f'{path}:{span}'
        elif tool in ('edit_file', 'write_file') and path:
            if tool == 'write_file' and ok:
                self.written[path] = int(result.get('size') or len(str(args.get('content', ''))))
            self.edits.append((path, ok, error if not ok else tool))
            self._touch(path)
            target = path
        elif tool == 'run_command':
            command = str(args.get('command', ''))
            output = '\n'.join(str(result.get(k) or '') for k in ('stdout', 'stderr', 'output')).strip()
            for hit in PATH.findall(output):
                self.search_hits[hit.removeprefix('./')] += 1
            status = str(result.get('exit_code', result.get('status', '')))
            self.commands.append((command, status, _tail(output, 12)))
            target = _short(command, 70)
        elif tool == 'submit_patch':
            self.submission = {k: result.get(k) for k in ('patch_size', 'files_changed')}
            target = ''
        else:
            target = _short(json.dumps(args, default=str), 70) if args else ''
        mark = 'ok' if ok else f'ERROR {error}'
        self.actions.append(f'{tool} {target} -> {mark}'.replace('  ', ' '))

    def _task(self) -> str:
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
        return '\n'.join(out)

    def _semantic(self) -> str:
        out = []
        for path, spans in list(self.views.items())[-8:]:
            out.append(f'- {path} viewed {len(spans)}x: lines {", ".join(spans[-5:])}')
        hits = [f'{p} ({n})' for p, n in self.search_hits.most_common(8) if p not in self.views]
        if hits:
            out.append('- seen in search output, not opened: ' + ', '.join(hits))
        return '\n'.join(out) or '- nothing examined yet'

    def _structural(self) -> str:
        if not self.graph.nodes:
            return '- no dependency graph for this repository'
        out = []
        linked = []
        for a, b in IDENT.findall(self.problem):
            for name in self.graph.match(a or b):
                if name not in linked:
                    linked.append(name)
        if linked:
            out.append('entities named in the issue: ' + ', '.join(linked[:10]))
        for module in reversed(self.focus[-3:]):
            defined = self.graph.defined_in(module, 12)
            if not defined:
                continue
            links = self.graph.cross_module(module, 8)
            out.append(f'module {module}')
            out.append('  defines: ' + ', '.join(n.rsplit('.', 1)[-1] for n in defined))
            if links:
                out.append('  call links to other modules: ' + '; '.join(links))
        return '\n'.join(out) or '- no graph entities linked yet'

    def _dynamic(self) -> str:
        out = []
        changed = Counter(p for p, ok, _ in self.edits if ok)
        failed = Counter(p for p, ok, _ in self.edits if not ok)
        if changed:
            out.append('files changed: ' + ', '.join(f'{p} ({n} edits)' for p, n in changed.items()))
        if failed:
            last = next(note for p, ok, note in reversed(self.edits) if not ok)
            out.append('failed edits: ' + ', '.join(f'{p} ({n})' for p, n in failed.items()) + f'; last error: {last}')
        scratch = [p for p in self.written if not _module(p) or '/' not in p]
        if scratch:
            out.append('new files (part of the patch unless deleted): ' + ', '.join(scratch))
        tests = [c for c in self.commands if any(w in c[0] for w in TEST_WORDS)]
        if tests:
            command, status, tail = tests[-1]
            out.append(f'last test or script run: {_short(command, 120)} (status {status})')
            if tail:
                out.append('  output tail:\n' + '\n'.join('    ' + line for line in tail.splitlines()))
        if self.submission:
            out.append(f'patch submitted: {self.submission}')
        else:
            out.append('patch submitted: no')
        return '\n'.join(out)

    def _history(self) -> str:
        used = len(self.actions)
        out = [f'tool calls used: {used} of {self.max_tool_calls}']
        start = max(0, used - HISTORY_SHOWN)
        if start:
            out.append(f'({start} earlier actions omitted)')
        out += [f'{i + 1}. {a}' for i, a in enumerate(self.actions[start:], start)]
        repeats = [f'{a} x{n}' for a, n in Counter(self.actions).items() if n >= 3]
        if repeats:
            out.append('repeated actions: ' + '; '.join(repeats[:5]))
        return '\n'.join(out)

    def render(self) -> str:
        fields = [('f_task', self._task()), ('f_semantic', self._semantic()),
                  ('f_structural', self._structural()), ('f_dynamic', self._dynamic()),
                  ('f_history', self._history())]
        body = '\n'.join(f'<{name}>\n{text}\n</{name}>' for name, text in fields)
        text = ('<agent_state>\nStructured summary of your work so far on this task. Older raw tool '
                'outputs are replaced by this summary; the most recent turns follow it verbatim.\n'
                f'{body}\n</agent_state>')
        if len(text) > MAX_STATE_CHARS:
            text = text[: MAX_STATE_CHARS - 20] + '\n…</agent_state>'
        return text


def recent_turns(contents: list[types.Content], keep: int) -> list[types.Content]:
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
                 keep_turns: int, log_path: Path | None) -> None:
        super().__init__(name='ontology_state')
        self.task_id = task_id
        self.state = OntologyState(problem, graph, max_tool_calls)
        self.keep_turns = keep_turns
        self.log_path = log_path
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
        state = self.state.render()
        tail = recent_turns(contents[1:], self.keep_turns)
        # The state joins the prompt's user turn, so turns still alternate user/model.
        first = types.Content(role='user', parts=[*(self.prompt.parts or []), types.Part(text=state)])
        llm_request.contents = [first, *tail]
        self.calls += 1
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'call': self.calls, 'raw_contents': len(contents),
                                    'sent_contents': len(llm_request.contents), 'state': state}) + '\n')
        return None


def install(*, data_dir: Path, part_dir: Path, current_task, max_tool_calls: int, keep_turns: int) -> None:
    """Give every task's ADK App its own OntologyStatePlugin."""
    from google.adk.apps.app import App
    from swegemma.harness import agent_runner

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
        )
        # First, because a plugin that returns a value stops later plugins' callbacks
        # (the harness's ToolErrorPlugin does this for tool errors). Ours always returns None.
        kwargs['plugins'] = [plugin, *kwargs.get('plugins', [])]
        return App(**kwargs)

    agent_runner.App = app_with_state
