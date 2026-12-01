"""Offline checks for Exp. 5's combined state (scripts/combined_state.py) and its training.
No GPU, sandbox or Gemma weights: a hashed bag-of-words embedder stands in for Gemma's token
embeddings, and a character estimate for its tokenizer.

  .venv/bin/python -m pytest tests/test_combined_state.py -q -s

Uses the synthetic SWE-Gym-like dataset from tests/test_fusion_state.py.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

pytest.importorskip('google.adk')
import combined_state as cs  # noqa: E402
import fusion_state as fs  # noqa: E402
import ontology_state as ont  # noqa: E402
import train_fusion as tf  # noqa: E402
from learned_fusion import CONTEXT_TYPES, ONTOLOGY_TYPES, FusionEncoder, selection_log_prob  # noqa: E402
from test_fusion_state import CORE, _Request, dataset  # noqa: E402,F401  (dataset is a fixture)

from google.genai import types  # noqa: E402


def _policy(mode='greedy', dim=64, k=3, count=lambda text: len(text) // 4, encoder=None, sha=''):
    torch.manual_seed(0)
    encoder = encoder or FusionEncoder(dim, 32, 4, context_types=ONTOLOGY_TYPES)
    return fs.FusionPolicy(encoder, fs.HashEmbedder(dim), mode=mode, temperature=1.0, top_k=k,
                           block_chars=fs.DEFAULT_BLOCK_CHARS, max_request_tokens=0, count_tokens=count,
                           encoder_sha=sha)


def _task(dataset, n):
    return json.loads((dataset / 'tasks.jsonl').read_text().splitlines()[n])


def _plugin(dataset, tmp_path, n=3, policy=None, limit=ont.DEFAULT_REQUEST_TOKENS, seed=1, log=True, graph=None):
    task = _task(dataset, n)
    index = fs.CodeIndex(dataset / 'fusion_index', task['instance_id'])
    return cs.CombinedStatePlugin(
        task_id=task['instance_id'], problem=task['problem_statement'],
        graph=graph or cs.graph_for(dataset, task, index, fallback=True), max_tool_calls=50, keep_turns=6,
        policy=policy or _policy(), max_request_tokens=limit, seed=seed, index=index,
        log_path=tmp_path / 'combined' / f'{task["instance_id"]}.jsonl' if log else None)


class ReadFile:
    name = 'read_file'


def _read_core(plugin):
    result = {'status': 'ok', 'content': CORE, 'start_line': 1}
    asyncio.run(plugin.after_tool_callback(tool=ReadFile(), tool_args={'filepath': '/workspace/pkg/core.py'},
                                           tool_context=None, result=result))
    call = types.Content(role='model', parts=[types.Part(function_call=types.FunctionCall(
        name='read_file', args={'filepath': '/workspace/pkg/core.py'}))])
    response = types.Content(role='user', parts=[types.Part(function_response=types.FunctionResponse(
        name='read_file', response=result))])
    return call, response, result


def test_encoder_types_are_part_of_the_checkpoint(tmp_path):
    FusionEncoder(16, 8, 2, context_types=ONTOLOGY_TYPES).save(tmp_path / 'combined.pt')
    model, _ = FusionEncoder.load(tmp_path / 'combined.pt')
    assert model.context_types == ONTOLOGY_TYPES and model.context_type.num_embeddings == 5
    # A checkpoint from before Exp. 5 has no context_types in its config: it is Exp. 4's.
    old = FusionEncoder(16, 8, 2)
    torch.save({'config': {k: v for k, v in old.config.items() if k != 'context_types'},
                'state_dict': old.state_dict(), 'metadata': {}}, tmp_path / 'old.pt')
    assert FusionEncoder.load(tmp_path / 'old.pt')[0].context_types == CONTEXT_TYPES
    with pytest.raises(ValueError):
        model.type_ids(['task'])


def test_context_items_cover_every_field(dataset):
    task = _task(dataset, 3)
    index = fs.CodeIndex(dataset / 'fusion_index', task['instance_id'])
    tracker = cs.Tracker(task['problem_statement'], cs.graph_for(dataset, task, index, fallback=True), 50)
    tracker.record('read_file', {'filepath': '/workspace/pkg/core.py'}, {'status': 'ok', 'content': CORE})
    tracker.record('edit_file', {'filepath': 'pkg/core.py', 'old_string': 'normpath', 'new_string': 'abspath'},
                   {'status': 'ok'})
    tracker.record('run_command', {'command': 'pytest tests'}, {'status': 'ok', 'exit_code': 1, 'stdout': 'FAILED'})
    items = cs.context_items(task['problem_statement'], tracker.ontology.select())
    kinds = [k for k, _ in items]
    assert set(kinds) == set(ONTOLOGY_TYPES)
    assert kinds[0] == 'f_task' and task['problem_statement'].strip()[:40] in items[0][1], 'issue text first'
    assert any('pkg/core.py' in t for k, t in items if k == 'f_semantic')
    assert any('pkg.core' in t for k, t in items if k == 'f_structural'), 'graph from the index (training)'
    assert any('abspath' in t for k, t in items if k == 'f_dynamic')
    assert sum(k == 'f_history' for k in kinds) <= cs.FIELD_ITEMS['f_history'] + 2
    feats = cs.featurize(fs.HashEmbedder(), task['problem_statement'], tracker.ontology, tracker.rec, index)
    assert feats.context_types.tolist() == [ONTOLOGY_TYPES.index(k) for k in kinds]
    flags = dict(zip(feats.pool, feats.flags.tolist()))
    assert all(flags[i][0] for i in feats.pool if index.paths[i] == 'pkg/core.py'), 'opened file flagged'
    copy = tracker.snapshot()
    assert copy.ontology.graph is tracker.ontology.graph and copy.rec is not tracker.rec


def test_evaluation_graph_matches_exp3(dataset):
    """Without a benchmark graph, evaluation uses none (as Exp. 3); only training falls back."""
    task = _task(dataset, 0)
    index = fs.CodeIndex(dataset / 'fusion_index', task['instance_id'])
    assert not cs.graph_for(dataset, task).nodes
    assert set(index.names) == cs.graph_for(dataset, task, index, fallback=True).nodes
    graphs = dataset / 'graphs'
    graphs.mkdir(exist_ok=True)
    path = graphs / f'synth_{task["base_commit"]}.json'
    path.write_text(json.dumps({'nodes': [{'name': 'pkg.core.Router'}], 'edges': []}))
    try:
        assert cs.graph_for(dataset, task, index, fallback=True).nodes == {'pkg.core.Router'}
    finally:
        path.unlink()


def test_plugin_rebuilds_request_with_selection_inside_state(dataset, tmp_path):
    plugin = _plugin(dataset, tmp_path)
    prompt = types.Content(role='user', parts=[types.Part(text='Fix the issue.')])
    request = _Request([prompt])
    asyncio.run(plugin.on_user_message_callback(invocation_context=None, user_message=prompt))
    asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
    assert len(request.contents) == 1 and len(prompt.parts) == 1, 'the session content itself is not modified'
    state = request.contents[0].parts[-1].text
    assert state.startswith('<agent_state>') and state.endswith('</selected_code>\n</agent_state>')
    assert '<task>' in state and '<actions_so_far>' in state and cs.GUIDE in state

    call, response, result = _read_core(plugin)
    request = _Request([prompt, call, response])
    asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
    assert request.contents[1:] == [call, response], 'recent raw turns kept as they are'
    assert request.contents[-1].parts[0].function_response.response == result, 'no block in the tool result'
    state = request.contents[0].parts[-1].text
    assert 'pkg/core.py lines 1-' in state and state.index('<code_viewed>') < state.index('<selected_code>')

    logs = [json.loads(l) for l in (tmp_path / 'combined' / 'synth_3.jsonl').read_text().splitlines()]
    assert [l['call'] for l in logs] == [1, 2] and all(l['injected'] and 'error' not in l for l in logs)
    second = logs[1]
    assert {k for k, _ in second['context']} == set(ONTOLOGY_TYPES)
    assert any(f[3] for f in second['flags']), 'entities shown on call 1 are flagged on call 2'
    assert second['request_tokens'] <= second['request_limit'] and second['token_counter'] == 'gemma'
    assert second['state'] == state and second['chosen_names'] and second['raw_chunks_kept'] == 1


def test_combined_state_extends_exp3_state(dataset, tmp_path):
    """Without a selection, the state is exactly Exp. 3's."""
    plugin = _plugin(dataset, tmp_path, log=False)
    _read_core(plugin)
    ontology = plugin.tracker.ontology
    assert cs._WithBlock(ontology, '').render() == ontology.render('structured')
    block = '<repository_context>\nheader\n\n### x\ncode\n</repository_context>'
    with_block = cs._WithBlock(ontology, block).render()
    assert with_block.replace(cs.GUIDE, '').replace('<selected_code>\nheader\n\n### x\ncode\n</selected_code>\n', '') \
        == ontology.render('structured')


def test_request_fits_limit_by_shrinking_fields_then_dropping_entities(dataset, tmp_path):
    """The five fields shrink first; entities are dropped only once the fields are at their floor."""
    prompt = types.Content(role='user', parts=[types.Part(text='Fix the issue.')])
    records = {}
    for limit in (ont.DEFAULT_REQUEST_TOKENS, 3500, 2400):
        plugin = _plugin(dataset, tmp_path, policy=_policy(k=5), limit=limit, log=False)
        plugin.prompt = prompt
        for n in range(3):  # three long files viewed: about 20,000 characters of state
            text = '\n'.join(f'line {n}-{i} = compute_value({i})' for i in range(400))
            asyncio.run(plugin.after_tool_callback(tool=ReadFile(), tool_args={'filepath': f'pkg/mod{n}.py'},
                                                   tool_context=None, result={'status': 'ok', 'content': text}))
        records[limit] = plugin.build([prompt], 'system')[1]
    full, tight, tighter = (records[k] for k in (ont.DEFAULT_REQUEST_TOKENS, 3500, 2400))
    assert full['shown'] == 5 and len(full['state']) > 15000
    assert tight['shown'] == 5 and len(tight['state']) < len(full['state']) / 2, 'fields shrink first'
    assert 0 < tighter['shown'] < 5, 'then entities are dropped'
    assert all(r['request_tokens'] <= r['request_limit'] for r in records.values())


def test_plugin_never_breaks_a_task(dataset, tmp_path):
    plugin = _plugin(dataset, tmp_path)
    for result in ({'status': 'ok', 'content': 'x', 'start_line': 'abc'}, None, 'plain text', {'status': 'error'}):
        asyncio.run(plugin.after_tool_callback(tool=ReadFile(), tool_args={'filepath': 'pkg/core.py'},
                                               tool_context=None, result=result))
    asyncio.run(plugin.on_tool_error_callback(tool=ReadFile(), tool_args=None, tool_context=None, error=ValueError('x')))
    assert len(plugin.tracker.rec.actions) == 5 and len(plugin.tracker.ontology.actions) == 5 and plugin.errors == 0

    prompt = types.Content(role='user', parts=[types.Part(text='Fix the issue.')])

    def broken(*args, **kwargs):
        raise RuntimeError('boom')
    # A selection failure keeps Exp. 3's state for that call.
    plugin.policy.encoder.forward = broken
    request = _Request([prompt])
    asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
    state = request.contents[0].parts[-1].text
    assert '<agent_state>' in state and '<selected_code>' not in state and plugin.errors == 1
    # Any other failure leaves the request unchanged.
    plugin.tracker.ontology.render = broken
    request = _Request([prompt])
    asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
    assert request.contents == [prompt] and plugin.errors == 3
    records = [json.loads(l) for l in (tmp_path / 'combined' / 'synth_3.jsonl').read_text().splitlines()]
    assert [r.get('error') for r in records if 'error' in r] == ['select', 'select', 'before_model']

    model_turn = types.Content(role='model', parts=[types.Part(text='thinking')])
    request = _Request([prompt, model_turn])
    asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
    assert request.contents == [prompt, model_turn], 'a request ending on a model turn is left alone'


def test_concurrent_states(dataset, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    policy = _policy()

    def one(n):
        plugin = _plugin(dataset, tmp_path, n=n, policy=policy, log=False)
        plugin.prompt = types.Content(role='user', parts=[types.Part(text='Fix it.')])
        _read_core(plugin)
        record = plugin.build([plugin.prompt], 'system')[1]
        return record['injected'] and not plugin.errors
    with ThreadPoolExecutor(4) as pool:
        assert all(pool.map(one, list(range(4)) * 5))


def _args(dataset, tmp_path, **extra):
    base = dict(data_dir=dataset, index_dir=dataset / 'fusion_index', embed_model=None, state='combined',
                exclude=tmp_path / 'none.json', log_dir=tmp_path / 'logs', seed=0, no_final=True)
    return argparse.Namespace(**{**base, **extra})


def test_warmstart_on_ontology_fields(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(fs, 'TokenEmbedder', lambda *_: fs.HashEmbedder())
    out = tmp_path / 'warm.pt'
    tf.warmstart(_args(dataset, tmp_path, task_list=dataset / 'valid.json', runs=[], states_per_run=4, out=out,
                       epochs=30, lr=3e-3, weight_decay=0.0, batch=4, held_out=0.25, attention_dim=32, heads=4,
                       min_states=5))
    summary = json.loads((tmp_path / 'logs' / 'warmstart_summary.json').read_text())
    before, after = summary['before_training'], summary['after_training']
    print('held-out entity@1 before/after:', before['learned/all/entity@1'], after['learned/all/entity@1'])
    assert after['learned/all/entity@1'] > before['learned/all/entity@1']
    assert summary['state'] == 'combined' and summary['context_types'] == list(ONTOLOGY_TYPES)
    model, meta = FusionEncoder.load(out)
    assert model.context_types == ONTOLOGY_TYPES and meta['stage'] == 'warmstart'


def test_warmstart_replays_traces_into_both_records(dataset, tmp_path):
    """Replayed states for training carry the ontology fields and the fusion recorder."""
    trace = tmp_path / 'trace_synth_3.json'
    steps = [{'source': 'agent', 'tool_calls': [{'function_name': 'read_file',
                                                 'arguments': {'filepath': '/workspace/pkg/core.py'}}],
              'observation': {'content': json.dumps({'status': 'ok', 'content': CORE, 'start_line': 1})}},
             {'source': 'agent', 'tool_calls': [{'function_name': 'run_command', 'arguments': {'command': 'pytest'}}],
              'observation': {'content': json.dumps({'status': 'ok', 'stdout': '1 failed'})}},
             {'source': 'agent', 'tool_calls': [{'function_name': 'submit_patch', 'arguments': {}}],
              'observation': {'content': json.dumps({'status': 'ok'})}}]
    trace.write_text(json.dumps({'steps': steps}))
    task = _task(dataset, 3)
    graph = cs.graph_for(dataset, task, fs.CodeIndex(dataset / 'fusion_index', 'synth_3'), fallback=True)
    states = tf.replayed_states(trace, 10, lambda: cs.Tracker(task['problem_statement'], graph, 50))
    assert [len(s.rec.actions) for s in states] == [1, 2]
    assert [len(s.ontology.actions) for s in states] == [1, 2] and states[1].ontology.tests


def test_grpo_on_combined_runs(dataset, tmp_path, monkeypatch):
    """Collect sampled runs with the combined plugin, reward runs whose first selection hit the
    gold entity, and check GRPO (reading <part>/combined logs) makes those selections more likely."""
    monkeypatch.setattr(fs, 'TokenEmbedder', lambda *_: fs.HashEmbedder())
    torch.manual_seed(0)
    init = tmp_path / 'init.pt'
    FusionEncoder(64, 32, 4, context_types=ONTOLOGY_TYPES).save(init, stage='warmstart')
    policy = _policy(mode='sample', k=2, encoder=FusionEncoder.load(init)[0], sha=fs.sha256(init))
    tasks = [_task(dataset, n) for n in range(8)]
    runs = []
    for seed in range(1, 5):
        part = tmp_path / f'collect_combined_seed{seed}' / 'part-001'
        rows = []
        for task in tasks:
            index = fs.CodeIndex(dataset / 'fusion_index', task['instance_id'])
            gold = set(fs.gold_entities(index, task['patch']))
            plugin = cs.CombinedStatePlugin(
                task_id=task['instance_id'], problem=task['problem_statement'], graph=cs.graph_for(dataset, task),
                max_tool_calls=50, keep_turns=6, policy=policy, index=index, seed=seed,
                log_path=part / 'combined' / f'{task["instance_id"]}.jsonl')
            request = _Request([types.Content(role='user', parts=[types.Part(text='Fix it.')])])
            asyncio.run(plugin.before_model_callback(callback_context=None, llm_request=request))
            log = json.loads((part / 'combined' / f'{task["instance_id"]}.jsonl').read_text().splitlines()[0])
            rows.append({'instance_id': task['instance_id'],
                         'resolved': bool(gold & {log['pool'][p] for p in log['chosen']})})
        (part / 'task_results.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
        runs.append(part.parent)
    groups = tf.load_groups(_args(dataset, tmp_path, runs=runs), {})
    assert groups and all(len(g) == 4 for g in groups.values())

    def mean_rewarded_logp(model):
        values = []
        for task_id, group in groups.items():
            index = fs.CodeIndex(dataset / 'fusion_index', task_id)
            for run in group:
                if run['reward']:
                    call = run['calls'][0]
                    ctx = [tuple(c) for c in call['context']]
                    emb = fs.HashEmbedder()([t for _, t in ctx])
                    logits = model(emb, model.type_ids([k for k, _ in ctx]), index.emb[call['pool']],
                                   torch.tensor(call['flags'], dtype=torch.float32))
                    values.append(selection_log_prob(logits, torch.tensor(call['chosen'])).item())
        return sum(values) / len(values)

    out = tmp_path / 'grpo.pt'
    tf.grpo(_args(dataset, tmp_path, runs=runs, init=init, out=out, epochs=3, lr=1e-2, clip=0.2, anchor=0.0))
    assert json.loads((tmp_path / 'logs' / 'grpo_summary.json').read_text())['stats']['groups with signal'] > 0
    before = mean_rewarded_logp(FusionEncoder.load(init)[0])
    after = mean_rewarded_logp(FusionEncoder.load(out)[0])
    print(f'mean log-prob of rewarded selections: {before:.3f} -> {after:.3f}')
    assert after > before
    with pytest.raises(SystemExit, match='context types'):
        tf.grpo(_args(dataset, tmp_path, runs=runs, init=init, out=out, epochs=1, lr=1e-2, clip=0.2, anchor=0.0,
                      state='fusion'))


def test_run_eval_wiring():
    """agents/combined: compaction off like Exp. 3, its own encoder, budgets and prompt as Exp. 3.
    Needs the harness (PACE); scripts/preflight_combined.py checks the full install there."""
    pytest.importorskip('litellm')
    pytest.importorskip('adk_eval_core')
    import run_eval
    import yaml

    assert run_eval.events_compaction(run_eval.COMBINED) is None
    assert run_eval.events_compaction(run_eval.FUSION) is not None
    state = yaml.safe_load((ROOT / 'agents/combined/state.yaml').read_text(encoding='utf-8'))
    assert state['representation'] == run_eval.COMBINED and 'request_tokens' not in state
    assert state['encoder'] == run_eval.ENCODER_STATES[run_eval.COMBINED]


def test_combined_agents_match_exp3_agent():
    """Same prompt, sampling, tools and budgets as agents/ontology; only state.yaml differs."""
    ontology = ROOT / 'agents/ontology'
    for name in ('combined', 'combined_sft', 'collect_combined'):
        agent = ROOT / 'agents' / name
        for rel in ('prompts/system.md', 'configs/sampling.yaml', 'eval_config.yaml'):
            assert (agent / rel).read_text() == (ontology / rel).read_text(), f'{name}/{rel}'
        tools = lambda p: (p / 'agent.yaml').read_text().split('instruction:', 1)[1]  # noqa: E731
        assert tools(agent) == tools(ontology), name
    for name in ('fusion', 'fusion_sft', 'collect_fusion'):
        assert (ROOT / 'agents' / name / 'eval_config.yaml').read_text() == (ontology / 'eval_config.yaml').read_text()
