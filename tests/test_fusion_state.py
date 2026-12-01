"""Offline checks for Exp. 4's fusion state and training. No GPU, sandbox or Gemma weights:
a hashed bag-of-words embedder stands in for Gemma's token embeddings.

  .venv/bin/python -m pytest tests/test_fusion_state.py -q -s

The trace test replays the archived 4-minute baseline traces in reports/baseline_12b/ only to
check parsing; nothing here trains on evaluation tasks.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import fusion_state as fs  # noqa: E402
import train_fusion as tf  # noqa: E402
from learned_fusion import FusionEncoder, selection_log_prob  # noqa: E402

ARCHIVE = ROOT / 'reports/baseline_12b/baseline_12b_seed1.tar.gz'
FUNCTIONS = ['parse_header', 'format_cookie', 'merge_params', 'resolve_path', 'encode_body', 'decode_query',
             'render_table', 'wrap_text', 'measure_width', 'split_lines', 'strip_ansi', 'pad_cell']

CORE = '''"""Core module."""
import os


class Router:
    def add_route(self, path):
        return resolve_path(path)

    def match(self, path):
        for route in self.routes:
            if route == path:
                return route
        return None


def resolve_path(path):
    return os.path.normpath(path)
'''


def repo_files(task: int) -> dict[str, str]:
    files = {'pkg/__init__.py': '', 'pkg/core.py': CORE, 'tests/test_core.py': 'def test_x():\n    assert True\n',
             'docs/example.py': 'def example():\n    return 1\n'}
    body = '\n\n'.join(f'def {name}(value):\n    """{name.replace("_", " ")} helper."""\n    return value\n'
                       for name in FUNCTIONS)
    files['pkg/helpers.py'] = f'"""Helpers {task}."""\n\n\n' + body
    return files


def write_snapshot(path: Path, files: dict[str, str]) -> None:
    with tarfile.open(path, 'w:gz') as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f'repo/{name}')  # wrapped in one folder, like some archives
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def helper_patch(files: dict[str, str], name: str) -> str:
    lines = files['pkg/helpers.py'].splitlines()
    at = next(i for i, l in enumerate(lines) if l.startswith(f'def {name}(')) + 3  # the return line, 1-based
    return (f'--- a/pkg/helpers.py\n+++ b/pkg/helpers.py\n@@ -{at - 1},3 +{at - 1},3 @@\n'
            f' {lines[at - 2]}\n-{lines[at - 1]}\n+    return value.strip()\n \n')


@pytest.fixture(scope='module')
def dataset(tmp_path_factory) -> Path:
    """A SWE-Gym-like data dir: 24 tasks, each asking to fix one helper, with indexes built."""
    root = tmp_path_factory.mktemp('swegym')
    (root / 'snapshots').mkdir()
    embedder = fs.HashEmbedder()
    tasks = []
    for n in range(24):
        name = FUNCTIONS[n % len(FUNCTIONS)]
        files = repo_files(n)
        task_id = f'synth_{n}'
        write_snapshot(root / 'snapshots' / f'{task_id}.tgz', files)
        tasks.append({'instance_id': task_id, 'repo': 'synth/synth', 'base_commit': f'{n:040d}',
                      'patch': helper_patch(files, name),
                      'problem_statement': f'`{name}` returns the value unchanged; {name.replace("_", " ")} should strip it.'})
        entities, neighbors = fs.build_index(fs.snapshot_files(root / 'snapshots', task_id))
        emb = embedder([fs.embedding_text(e) for e in entities])
        fs.save_index(root / 'fusion_index', task_id, entities, neighbors, emb, embedder.name)
    (root / 'tasks.jsonl').write_text('\n'.join(json.dumps(t) for t in tasks) + '\n')
    (root / 'valid.json').write_text(json.dumps([t['instance_id'] for t in tasks]))
    return root


def test_index_entities_and_gold(dataset):
    files = fs.snapshot_files(dataset / 'snapshots', 'synth_0')
    assert 'pkg/core.py' in files, 'the wrapping folder is stripped'
    index = fs.CodeIndex(dataset / 'fusion_index', 'synth_0')
    assert not any(p.startswith('tests/') for p in index.paths), 'test files are not candidates'
    names = set(index.names)
    assert {'pkg.core', 'pkg.core.Router', 'pkg.core.Router.match', 'pkg.core.resolve_path'} <= names
    add_route = index.names.index('pkg.core.Router.add_route')
    assert index.names.index('pkg.core.resolve_path') in index.neighbors[add_route], 'call edge'
    assert index.names.index('pkg.core.Router') in index.neighbors[add_route], 'class membership edge'
    task = json.loads((dataset / 'tasks.jsonl').read_text().splitlines()[0])
    assert [index.names[i] for i in fs.gold_entities(index, task['patch'])] == ['pkg.helpers.parse_header']


def test_changed_lines_handles_insertions_and_new_files():
    patch = ('--- a/x.py\n+++ b/x.py\n@@ -10,2 +10,3 @@\n a\n+b\n c\n'
             '--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+x\n')
    assert fs.changed_lines(patch) == {'x.py': {11}}


def _policy(mode='greedy', dim=64, k=3):
    torch.manual_seed(0)
    return fs.FusionPolicy(FusionEncoder(dim, 32, 4), fs.HashEmbedder(dim), mode=mode, temperature=1.0, top_k=k,
                           block_chars=fs.DEFAULT_BLOCK_CHARS, max_request_tokens=24000,
                           count_tokens=lambda text: len(text) // 4)


class _Request:
    def __init__(self, contents):
        from google.genai import types
        self.contents = contents
        self.config = types.GenerateContentConfig(system_instruction='You are an agent.')


def test_plugin_injects_into_latest_message_only(dataset, tmp_path):
    types = pytest.importorskip('google.genai.types')
    index = fs.CodeIndex(dataset / 'fusion_index', 'synth_3')
    plugin = fs.FusionStatePlugin(task_id='synth_3', problem='fix `format_cookie`', index=index, policy=_policy(),
                                  log_path=tmp_path / 'fusion' / 'synth_3.jsonl', seed=1)
    prompt = types.Content(role='user', parts=[types.Part(text='Fix the issue.')])
    request = _Request([prompt])
    asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
    assert len(request.contents) == 1 and len(request.contents[0].parts) == 2
    assert '<repository_context>' in request.contents[0].parts[1].text
    assert len(prompt.parts) == 1, 'the session content itself is not modified'

    call = types.Content(role='model', parts=[types.Part(function_call=types.FunctionCall(
        name='read_file', args={'filepath': '/workspace/pkg/core.py'}))])
    result = {'status': 'ok', 'content': CORE, 'start_line': 1}
    response = types.Content(role='user', parts=[types.Part(function_response=types.FunctionResponse(
        name='read_file', response=result))])

    class Tool:
        name = 'read_file'
    asyncio.run(plugin.after_tool_callback(tool=Tool(), tool_args={'filepath': '/workspace/pkg/core.py'},
                                           tool_context=None, result=result))
    request = _Request([prompt, call, response])
    asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
    sent = request.contents[-1].parts[0].function_response.response
    assert sent['content'] == CORE and sent['repository_context'].startswith('<repository_context>')
    assert 'repository_context' not in response.parts[0].function_response.response
    assert request.contents[0] is prompt and request.contents[1] is call, 'earlier turns unchanged (prefix cache)'

    logs = [json.loads(l) for l in (tmp_path / 'fusion' / 'synth_3.jsonl').read_text().splitlines()]
    assert [l['call'] for l in logs] == [1, 2] and all(l['injected'] for l in logs)
    second = logs[1]
    flags = dict(zip(second['pool'], second['flags']))
    in_core = [i for i in second['pool'] if index.paths[i] == 'pkg/core.py']
    assert in_core and all(flags[i][0] == 1 for i in in_core), 'opened file flagged'
    assert any(f[3] for f in second['flags']), 'entities shown on call 1 are flagged on call 2'
    assert [k for k, _ in second['context']][:1] == ['task'] and 'code' in [k for k, _ in second['context']]


def test_block_shrinks_to_fit_request(dataset, tmp_path):
    types = pytest.importorskip('google.genai.types')
    index = fs.CodeIndex(dataset / 'fusion_index', 'synth_3')
    prompt = types.Content(role='user', parts=[types.Part(text='Fix the issue.')])
    sizes = {}
    for limit in (24000, 2150, 0):  # tools take 2,000 counted tokens; 2,150 fits only part of the block
        policy = _policy(k=5)
        policy.max_request_tokens = limit
        log = tmp_path / f'{limit}.jsonl'
        plugin = fs.FusionStatePlugin(task_id='synth_3', problem='fix `format_cookie`', index=index,
                                      policy=policy, log_path=log)
        request = _Request([prompt])
        asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
        sizes[limit] = json.loads(log.read_text())['block_chars']
    assert sizes[24000] > sizes[2150] > 0 and sizes[0] == 0


def test_replay_archived_traces():
    if not ARCHIVE.exists():
        pytest.skip('no archived baseline run')
    calls = 0
    with tarfile.open(ARCHIVE) as tar:
        members = [m for m in tar.getmembers() if '/traces/' in m.name and m.isfile()][:40]
        for member in members:
            rec = fs.Recorder()
            steps = json.loads(tar.extractfile(member).read())['steps']
            for kind, payload in fs.replay_trace_steps(steps):
                if kind == 'model':
                    calls += 1
                    items = rec.context_items('issue text')
                    assert items[0][0] == 'task'
                else:
                    rec.record(*payload)
            assert len(rec.actions) == sum(len(s['tool_calls']) for s in steps
                                           if s.get('source') == 'agent' and s.get('tool_calls'))
            if any(a.startswith('read_file') and a.endswith('ok') for a in rec.actions):
                assert rec.views and rec.files, 'file reads are recorded as code views'
    assert calls > 100


def test_selection_log_prob_matches_sampling_distribution():
    """The Plackett-Luce log-prob used for GRPO is the probability of Gumbel top-k's ordered draw."""
    torch.manual_seed(0)
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0])
    counts = {}
    generator = torch.Generator().manual_seed(0)
    for _ in range(20000):
        draw = tuple(fs.choose(logits, 2, 'sample', 1.0, generator).tolist())
        counts[draw] = counts.get(draw, 0) + 1
    top = max(counts, key=counts.get)
    expected = selection_log_prob(logits, torch.tensor(top)).exp().item()
    assert abs(counts[top] / 20000 - expected) < 0.02


def _args(dataset, tmp_path, **extra):
    base = dict(data_dir=dataset, index_dir=dataset / 'fusion_index', embed_model=None,
                exclude=tmp_path / 'none.json', log_dir=tmp_path / 'logs', seed=0, no_final=True, state='fusion')
    return argparse.Namespace(**{**base, **extra})


def test_warmstart_learns_localization(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(fs, 'TokenEmbedder', lambda *_: fs.HashEmbedder())
    out = tmp_path / 'warm.pt'
    tf.warmstart(_args(dataset, tmp_path, task_list=dataset / 'valid.json', runs=[], states_per_run=4, out=out,
                       epochs=30, lr=3e-3, weight_decay=0.0, batch=4, held_out=0.25, attention_dim=32, heads=4,
                       min_states=5))
    summary = json.loads((tmp_path / 'logs' / 'warmstart_summary.json').read_text())
    before, after = summary['before_training'], summary['after_training']
    print('held-out entity@1 before/after:', before['learned/all/entity@1'], after['learned/all/entity@1'])
    assert after['learned/all/entity@1'] > before['learned/all/entity@1']
    assert after['learned/all/entity@1'] >= after['cosine/all/entity@1']
    assert after['gold_in_live_pool'] == 1.0
    model, meta = FusionEncoder.load(out)
    assert meta['stage'] == 'warmstart' and model.config['input_dim'] == 64


def test_warmstart_refuses_evaluation_tasks(dataset, tmp_path):
    exclude = tmp_path / 'valid_tasks.json'
    exclude.write_text(json.dumps(['synth_5']))
    with pytest.raises(SystemExit, match='evaluation tasks'):
        tf.warmstart(_args(dataset, tmp_path, task_list=dataset / 'valid.json', runs=[], states_per_run=4,
                           out=tmp_path / 'x.pt', epochs=1, lr=1e-3, weight_decay=0.0, batch=4, held_out=0.25,
                           attention_dim=32, heads=4, exclude=exclude, min_states=5))


def test_grpo_raises_probability_of_rewarded_selections(dataset, tmp_path, monkeypatch):
    """Collect sampled runs with the plugin, reward the runs whose first selection included the
    gold entity, and check GRPO makes those selections more likely."""
    types = pytest.importorskip('google.genai.types')
    monkeypatch.setattr(fs, 'TokenEmbedder', lambda *_: fs.HashEmbedder())
    torch.manual_seed(0)
    init = tmp_path / 'init.pt'
    FusionEncoder(64, 32, 4).save(init, stage='warmstart')
    encoder, _ = FusionEncoder.load(init)
    policy = fs.FusionPolicy(encoder, fs.HashEmbedder(), mode='sample', temperature=1.0, top_k=2,
                             block_chars=fs.DEFAULT_BLOCK_CHARS, max_request_tokens=24000, encoder_sha=fs.sha256(init))
    tasks = [json.loads(l) for l in (dataset / 'tasks.jsonl').read_text().splitlines()][:8]
    runs = []
    for seed in range(1, 5):
        part = tmp_path / f'collect_fusion_seed{seed}' / 'part-001'
        rows = []
        for task in tasks:
            index = fs.CodeIndex(dataset / 'fusion_index', task['instance_id'])
            gold = set(fs.gold_entities(index, task['patch']))
            plugin = fs.FusionStatePlugin(task_id=task['instance_id'], problem=task['problem_statement'], index=index,
                                          policy=policy, log_path=part / 'fusion' / f'{task["instance_id"]}.jsonl',
                                          seed=seed)
            request = _Request([types.Content(role='user', parts=[types.Part(text='Fix it.')])])
            asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
            log = json.loads((part / 'fusion' / f'{task["instance_id"]}.jsonl').read_text().splitlines()[0])
            rows.append({'instance_id': task['instance_id'],
                         'resolved': bool(gold & {log['pool'][p] for p in log['chosen']})})
        (part / 'task_results.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
        runs.append(part.parent)
    out = tmp_path / 'grpo.pt'
    groups = tf.load_groups(_args(dataset, tmp_path, runs=runs), {})

    def mean_rewarded_logp(model):
        values = []
        for task_id, group in groups.items():
            index = fs.CodeIndex(dataset / 'fusion_index', task_id)
            for run in group:
                if run['reward']:
                    call = run['calls'][0]
                    ctx = [tuple(c) for c in call['context']]
                    emb = fs.HashEmbedder()([t for _, t in ctx], keep_tail=[k == 'observation' for k, _ in ctx])
                    logits = model(emb, torch.tensor([fs.CONTEXT_TYPES.index(k) for k, _ in ctx]),
                                   index.emb[call['pool']], torch.tensor(call['flags'], dtype=torch.float32))
                    values.append(selection_log_prob(logits, torch.tensor(call['chosen'])).item())
        return sum(values) / len(values)

    tf.grpo(_args(dataset, tmp_path, runs=runs, init=init, out=out, epochs=3, lr=1e-2, clip=0.2, anchor=0.0))
    summary = json.loads((tmp_path / 'logs' / 'grpo_summary.json').read_text())
    assert summary['stats']['groups with signal'] > 0
    before = mean_rewarded_logp(FusionEncoder.load(init)[0])
    after = mean_rewarded_logp(FusionEncoder.load(out)[0])
    print(f'mean log-prob of rewarded selections: {before:.3f} -> {after:.3f}')
    assert after > before


def test_grpo_tasks_puts_successes_first(dataset, tmp_path):
    part = tmp_path / 'collect_raw_seed1' / 'part-001'
    part.mkdir(parents=True)
    part.joinpath('task_results.jsonl').write_text(
        json.dumps({'instance_id': 'synth_7', 'resolved': True}) + '\n'
        + json.dumps({'instance_id': 'synth_8', 'resolved': False}) + '\n')
    out = tmp_path / 'grpo_tasks.json'
    tf.grpo_tasks(_args(dataset, tmp_path, task_list=dataset / 'valid.json', runs=[part.parent], max_tasks=3, out=out))
    chosen = json.loads(out.read_text())
    assert len(chosen) == 3 and 'synth_7' in chosen


def test_embedding_table_and_bag_mean(tmp_path):
    safetensors = pytest.importorskip('safetensors.torch')
    table = torch.randn(10, 6, dtype=torch.bfloat16)
    safetensors.save_file({'model.language_model.embed_tokens.weight': table,
                           'model.language_model.embed_tokens_per_layer.weight': torch.zeros(10, 2)},
                          str(tmp_path / 'model-00001.safetensors'))
    loaded = fs.load_embedding_table(tmp_path)
    assert loaded.dtype == torch.float32 and torch.equal(loaded, table.float())
    means = fs.bag_mean([[1, 2], [], [3]], loaded)
    assert torch.allclose(means[0], (loaded[1] + loaded[2]) / 2) and means[1].abs().sum() == 0
    assert torch.allclose(means[2], loaded[3])
    safetensors.save_file({'model.embed_tokens.weight_packed': torch.zeros(10, 3, dtype=torch.int32)},
                          str(tmp_path / 'model-00001.safetensors'))
    with pytest.raises(SystemExit, match='embed_tokens'):
        fs.load_embedding_table(tmp_path)


def test_plugin_never_breaks_a_task(dataset, tmp_path):
    """Plugin errors are logged and the request goes out unchanged; odd tool results are fine."""
    types = pytest.importorskip('google.genai.types')
    index = fs.CodeIndex(dataset / 'fusion_index', 'synth_3')
    log = tmp_path / 'fusion' / 'synth_3.jsonl'
    plugin = fs.FusionStatePlugin(task_id='synth_3', problem='fix it', index=index, policy=_policy(), log_path=log)

    class Tool:
        name = 'read_file'
    for result in ({'status': 'ok', 'content': 'x', 'start_line': 'abc'}, None, 'plain text', {'status': 'error'}):
        asyncio.run(plugin.after_tool_callback(tool=Tool(), tool_args={'filepath': 'pkg/core.py'},
                                               tool_context=None, result=result))
    asyncio.run(plugin.on_tool_error_callback(tool=Tool(), tool_args=None, tool_context=None, error=ValueError('x')))
    assert len(plugin.rec.actions) == 5 and plugin.errors == 0

    def broken(*args, **kwargs):
        raise RuntimeError('boom')
    plugin.policy.decide = broken
    prompt = types.Content(role='user', parts=[types.Part(text='Fix the issue.')])
    request = _Request([prompt])
    asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
    assert request.contents == [prompt] and plugin.errors == 1
    record = json.loads(log.read_text().splitlines()[-1])
    assert record['error'] == 'before_model' and 'boom' in record['traceback']

    model_turn = types.Content(role='model', parts=[types.Part(text='thinking')])
    request = _Request([prompt, model_turn])
    asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
    assert request.contents == [prompt, model_turn], 'a request ending on a model turn is left alone'


def test_concurrent_decisions_and_index_cache(dataset):
    """Four tasks deciding at once (as with concurrency 4) all succeed, and the index cache is bounded."""
    from concurrent.futures import ThreadPoolExecutor

    policy = _policy()
    indexes = [fs.load_index(dataset / 'fusion_index', f'synth_{n}') for n in range(4)]
    with ThreadPoolExecutor(4) as pool:
        outs = list(pool.map(lambda ix: policy.decide('fix `format_cookie`', fs.Recorder(), ix, None, 'request'),
                             indexes * 5))
    assert all(o['block'] for o in outs)
    for n in range(20):
        fs.load_index(dataset / 'fusion_index', f'synth_{n}')
    assert len(fs._INDEX_CACHE) <= fs.INDEX_CACHE_SIZE
    index = indexes[0]
    full = index.cosine(torch.ones(index.emb.shape[1]))
    assert torch.allclose(full[[1, 3]], index.cosine(torch.ones(index.emb.shape[1]), [1, 3]), atol=1e-5)
