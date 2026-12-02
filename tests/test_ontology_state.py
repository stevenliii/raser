"""Offline checks for the ontology state (scripts/ontology_state.py). No GPU or sandbox needed.

  .venv/bin/python -m pytest tests/test_ontology_state.py -q -s

Replays the archived 4-minute baseline traces in reports/baseline_12b/. data/tasks.jsonl is
needed for the leakage check. Graph checks use whatever graphs are in data/graphs; on a
laptop that's only the tasks downloaded for the sandbox.
"""
from __future__ import annotations

import asyncio
import json
import re
import statistics
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import ontology_state as o  # noqa: E402

ARCHIVE = ROOT / 'reports/baseline_12b/baseline_12b_seed1.tar.gz'
TASKS = ROOT / 'data/tasks.jsonl'
GRAPHS = ROOT / 'data/graphs'
TOOLS_CHARS = 5632  # the nine tool declarations, measured with scripts/build_sft_data.py


@pytest.fixture(scope='session')
def traces(tmp_path_factory) -> dict[str, Path]:
    if not ARCHIVE.exists():
        pytest.skip('no archived baseline run')
    out = tmp_path_factory.mktemp('seed1')
    with tarfile.open(ARCHIVE) as tar:
        members = [m for m in tar.getmembers() if '/traces/' in m.name and m.isfile()]
        tar.extractall(out, members=members, filter='data')
    return {p.stem.removeprefix('trace_'): p for p in out.rglob('trace_*.json')}


@pytest.fixture(scope='session')
def tasks() -> dict[str, dict]:
    if not TASKS.exists():
        pytest.skip('no data/tasks.jsonl')
    with open(TASKS, encoding='utf-8') as f:
        return {t['instance_id']: t for t in map(json.loads, f)}


def graph_for(task: dict) -> o.CodeGraph:
    return o.CodeGraph(next(iter(sorted(GRAPHS.glob(f'*_{task["base_commit"]}.json'))), None))


def replay(path: Path):
    """Yield (tool, args, result, model chars, response chars) for each tool call in a trace."""
    for step in json.loads(path.read_text(encoding='utf-8')).get('steps', []):
        if step.get('source') != 'agent' or not step.get('tool_calls'):
            continue
        raw = (step.get('observation') or {}).get('content')
        try:
            result = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            result = {'status': 'ok', 'output': raw}
        thought = len(step.get('message') or '')
        for call in step['tool_calls']:
            args = call.get('arguments') or {}
            yield call['function_name'], args, result or {'status': 'ok'}, thought + len(json.dumps(args)), len(raw or '')
            thought = 0


def test_replay_fits_budgets(traces, tasks):
    """Every model call of all 112 seed-1 runs: each field within budget, nothing essential
    cut, both formats hold the same items, and the request leaves room for the output."""
    keep_turns, state_sizes, requests, shrunk, calls = 6, [], [], 0, 0
    for task_id, path in sorted(traces.items()):
        task = tasks[task_id]
        steps = json.loads(path.read_text(encoding='utf-8'))['steps']
        prompt_chars = sum(len(s.get('message') or '') for s in steps if s['source'] in ('system', 'user'))
        state = o.OntologyState(task['problem_statement'], graph_for(task), 50)
        turns = []
        for tool, args, result, model_chars, response_chars in replay(path):
            state.record(tool, args, result)
            turns.append(model_chars + response_chars)
            calls += 1
            # The plugin's budget: what's left after the prompts, tools and recent raw turns.
            other = prompt_chars + sum(turns[-(keep_turns // 2):])
            budget = o.state_budget(o.DEFAULT_STATE_TOKENS, o.DEFAULT_REQUEST_TOKENS, other)
            shrunk += budget < o.DEFAULT_STATE_TOKENS
            structured = state.render('structured', budget)
            flat = state.render('flat', budget)
            assert o.estimate_tokens(structured) <= budget * 1.05, (task_id, calls)
            for name in o.FIELDS:
                tag = o.LABELS[name]
                assert f'<{tag}>' in structured and f'</{tag}>' in structured
                assert f'<{tag}>' not in flat and name not in structured
            assert 'tool calls used:' in structured and 'patch submitted:' in structured
            for items in state.select(budget).values():
                for item in items:
                    assert item.text in structured and item.text in flat, (task_id, item.text[:80])
            state_sizes.append(o.estimate_tokens(structured))
            requests.append(o.TOOLS_TOKENS + o.estimate_tokens('x' * (other + len(structured))))
    assert len(traces) == 112
    over = sum(r > o.DEFAULT_REQUEST_TOKENS for r in requests)
    print(f'\n{calls} model calls: state tokens median {statistics.median(state_sizes)}, max {max(state_sizes)}; '
          f'request tokens median {statistics.median(requests)}, max {max(requests)}; '
          f'state shrunk on {shrunk} calls; over {o.DEFAULT_REQUEST_TOKENS}: {over}')
    assert over == 0


def test_code_views_edits_and_commands():
    source = 'def f(x):\n    return x\n\n\ndef g():\n    pass\n'
    state = o.OntologyState('`f` should strip whitespace.', o.CodeGraph(None), 50)
    state.record('read_file', {'filepath': 'pkg/mod.py'},
                 {'status': 'ok', 'filepath': 'pkg/mod.py', 'content': source, 'start_line': 1, 'end_line': 6})
    state.record('edit_file', {'filepath': 'pkg/mod.py', 'old_string': 'return x', 'new_string': 'return x.strip()'},
                 {'status': 'ok', 'occurrences': 1, 'diff': '@@ -1,2 +1,2 @@\n-    return x\n+    return x.strip()'})
    state.record('edit_file', {'filepath': 'pkg/mod.py', 'old_string': 'nope', 'new_string': 'x'},
                 {'status': 'error', 'error_type': 'FileEditError', 'error_message': 'old_string not found'})
    state.record('write_file', {'filepath': 'repro.py', 'content': 'from pkg.mod import f\nprint(f(" a "))\n'},
                 {'status': 'ok', 'filepath': 'repro.py', 'size': 40})
    state.record('run_command', {'command': 'cd /workspace && python repro.py'},
                 {'status': 'ok', 'stdout': 'a', 'stderr': '', 'exit_code': 0})
    state.record('run_command', {'command': 'python -m pytest tests/test_mod.py -q'},
                 {'status': 'error', 'error_type': 'CommandError', 'error_message': '',
                  'details': "{'stdout': '1 failed', 'stderr': 'AssertionError', 'exit_code': 1}"})
    state.record('run_command', {'command': 'grep -rn "def f" pkg'},
                 {'status': 'ok', 'stdout': 'pkg/mod.py:1:def f(x):\npkg/other.py:3:f(1)', 'exit_code': 0})
    text = state.render('structured')
    assert 'return x.strip()' in text and '(includes your edits)' in text           # f_semantic: code, edited
    assert '-    return x\n+    return x.strip()' in text                           # f_dynamic: the hunk
    assert 'failed edits: pkg/mod.py (1); last error: old_string not found' in text
    assert 'new file repro.py (first lines):' in text and 'new files (part of the patch' in text
    assert 'last test run: python -m pytest tests/test_mod.py -q (status 1)' in text and '1 failed' in text
    assert 'last other command: python repro.py (status 0)' in text                 # not labeled a test
    assert '$ grep -rn "def f" pkg' in text and 'pkg/other.py (1)' in text
    assert 'tool calls used: 7 of 50' in text and '2. edit_file pkg/mod.py -> ok' in text


def test_edit_elsewhere_marks_shift():
    state = o.OntologyState('issue', o.CodeGraph(None), 50)
    state.record('read_file', {'filepath': 'a.py', 'start_line': 50, 'end_line': 52},
                 {'status': 'ok', 'content': 'x = 1\ny = 2\n', 'start_line': 50, 'end_line': 52})
    state.record('edit_file', {'filepath': 'a.py', 'old_string': 'import os', 'new_string': 'import os\nimport re'},
                 {'status': 'ok', 'diff': '+import re'})
    assert 'line numbers may have shifted' in state.render()


def test_structural_uses_local_graphs(traces, tasks):
    checked = 0
    for task_id, path in traces.items():
        graph = graph_for(tasks[task_id])
        if not graph.nodes:
            continue
        state = o.OntologyState(tasks[task_id]['problem_statement'], graph, 50)
        for tool, args, result, *_ in replay(path):
            state.record(tool, args, result)
        text = state.render()
        assert 'module ' in text and 'defines:' in text, task_id
        checked += 1
    if not checked:
        pytest.skip('no graphs for traced tasks in data/graphs')
    print(f'\nf_structural checked on {checked} tasks with local graphs')


def test_no_reference_patch_or_new_tests_in_initial_state(tasks):
    """Before any action the state holds only the issue and base-commit graph facts."""
    leaks = []
    for task_id, task in tasks.items():
        text = o.OntologyState(task['problem_statement'], graph_for(task), 50).render()
        added = [line[1:].strip() for line in (task['patch'] + task['test_patch']).splitlines()
                 if line.startswith('+') and not line.startswith('+++')]
        # A bare name (such as an import list entry) already exists at the base commit.
        leaks += [(task_id, line) for line in added
                  if len(line) > 30 and not re.fullmatch(r'[\w.]+,?', line)
                  and line not in task['problem_statement'] and line in text]
    assert len(tasks) == 129 and not leaks, leaks[:5]


def test_plugin_rewrites_request():
    from google.adk.models import LlmRequest
    from google.genai import types

    def call(name, args, i):
        return types.Content(role='model', parts=[types.Part(function_call=types.FunctionCall(id=f'c{i}', name=name, args=args))])

    def response(name, result, i):
        return types.Content(role='user', parts=[types.Part(function_response=types.FunctionResponse(id=f'c{i}', name=name, response=result))])

    class Tool:
        def __init__(self, name):
            self.name = name

    plugin = o.OntologyStatePlugin(task_id='t', problem='`get_value` returns padded strings.', graph=o.CodeGraph(None),
                                   max_tool_calls=50, keep_turns=4, log_path=None)
    prompt = types.Content(role='user', parts=[types.Part(text='Problem Statement:\n`get_value` returns padded strings.')])
    steps = [
        ('read_file', {'filepath': 'pkg/util.py'},
         {'status': 'ok', 'filepath': 'pkg/util.py', 'content': 'def get_value(s):\n    return s\n', 'start_line': 1, 'end_line': 2}),
        ('edit_file', {'filepath': 'pkg/util.py', 'old_string': 'return s', 'new_string': 'return s.strip()'},
         {'status': 'ok', 'diff': '-    return s\n+    return s.strip()'}),
        ('run_command', {'command': 'pytest -q'}, {'status': 'ok', 'stdout': '3 passed', 'exit_code': 0}),
    ]
    contents = [prompt]
    asyncio.run(plugin.on_user_message_callback(invocation_context=None, user_message=prompt))
    for i, (name, args, result) in enumerate(steps, 1):
        contents += [call(name, args, i), response(name, result, i)]
        asyncio.run(plugin.after_tool_callback(tool=Tool(name), tool_args=args, tool_context=None, result=result))

    request = LlmRequest(contents=list(contents))
    assert asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request)) is None
    new = request.contents
    assert [c.role for c in new] == ['user', 'model', 'user', 'model', 'user']
    head = new[0].parts[-1].text
    assert head.startswith('<agent_state>') and 'return s.strip()' in head and '3 passed' in head
    ids = [p.function_call.id for c in new for p in c.parts if p.function_call]
    answered = [p.function_response.id for c in new for p in c.parts if p.function_response]
    assert ids == answered == ['c2', 'c3']

    # First call of a task: just the prompt and the state.
    request = LlmRequest(contents=[prompt])
    asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
    assert len(request.contents) == 1 and request.contents[0].role == 'user'


def test_run_eval_wiring(monkeypatch, tmp_path):
    """State agents get the plugin and no compaction; the raw baseline keeps compaction."""
    import run_eval
    import yaml
    from google.adk.agents import LlmAgent
    from swegemma.harness import agent_runner

    assert run_eval.events_compaction('raw') is not None
    assert run_eval.events_compaction('ontology') is None and run_eval.events_compaction('ontology_flat') is None
    for name, fmt in (('ontology', 'structured'), ('ontology_flat', 'flat')):
        state = yaml.safe_load((ROOT / 'agents' / name / 'state.yaml').read_text(encoding='utf-8'))
        assert run_eval.STATE_FORMATS[state['representation']] == fmt
    assert not (ROOT / 'agents/gemma_baseline/state.yaml').exists()

    (tmp_path / 'tasks.jsonl').write_text(json.dumps(
        {'instance_id': 't1', 'base_commit': 'none', 'problem_statement': 'issue'}) + '\n', encoding='utf-8')
    monkeypatch.setattr(agent_runner, 'App', agent_runner.App)  # restored after the test
    o.install(data_dir=tmp_path, part_dir=tmp_path / 'part', current_task=run_eval.CURRENT_TASK,
              max_tool_calls=50, keep_turns=6, fmt='flat')
    token = run_eval.CURRENT_TASK.set('t1')
    try:
        app = agent_runner.App(name='app', root_agent=LlmAgent(name='a', model='openai/x'))
    finally:
        run_eval.CURRENT_TASK.reset(token)
    plugin = app.plugins[0]
    assert isinstance(plugin, o.OntologyStatePlugin) and plugin.fmt == 'flat'


def test_fit_request_with_dense_tokens():
    """Content that takes a token for every 1-2 characters (escape codes, box drawing) must
    still fit: older raw turns are dropped and the state shrinks, keeping the latest turn."""
    state = o.OntologyState('`render` draws the wrong border.', o.CodeGraph(None), 50)
    for i in range(30):
        state.record('read_file', {'filepath': f'rich/m{i}.py'}, {'status': 'ok', 'content': '\u2500\x1b[1m' * 3000})
    dense = lambda text: int(len(text) / 1.3) + 1  # noqa: E731
    chunks = ['\x1b[31m' * 4000, '\u2502' * 9000, 'latest ' * 2000]
    limit = 24000  # a 32,768-token context, so the turns are large enough to force dropping
    text, keep, budget, total = o.fit_request(state, 'structured', dense, 4000, chunks, limit)
    assert total <= limit, total
    assert 1 <= keep < len(chunks) and text.startswith('<agent_state>')
    # With room to spare, nothing is dropped and the state keeps its full budget.
    text, keep, budget, total = o.fit_request(state, 'structured', o.estimate_tokens, 4000, ['short'], o.DEFAULT_REQUEST_TOKENS)
    assert keep == 1 and budget == state.max_tokens and total <= o.DEFAULT_REQUEST_TOKENS
