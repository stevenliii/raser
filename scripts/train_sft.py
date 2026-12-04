#!/usr/bin/env python
"""Exp. 2 stage C: LoRA supervised fine-tuning of Gemma 4 12B on resolved agent runs.

  train_sft.py --data data/sft/raw_state.jsonl --model models/gemma-4-12b-it \
      --out agents/raw_state_sft/adapters/raw_sft

Each example is rendered with the model's own chat template, with the harness's tool schemas
and thinking on, as at evaluation time. Loss covers only the model's turns: thoughts, text and
tool calls, in Gemma's native call format. Prompts, tool results and harness messages are
context only.

One job does everything, to keep the number of PACE jobs down:
  1. render and check the data, and stop if there are fewer than --min-examples examples
  2. train a few steps and stop if the loss isn't finite (the old separate smoke test)
  3. train the full run, choosing epochs from the data size, with a held-out loss
  4. save a PEFT adapter (adapter_config.json, adapter_model.safetensors) that vLLM serves on
     the 4-bit QAT checkpoint

The base is the full-precision gemma-4-12b-it, because the QAT checkpoint is stored packed in
4 bits. Logits are computed only at target positions, since the full sequence's logits over a
262k vocabulary would need tens of gigabytes.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LORA_TARGETS = r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'


def template_messages(messages: list[dict]) -> list[dict]:
    """Chat-template input: tool-call arguments as dicts, so they render in Gemma's native format."""
    out = []
    for message in messages:
        message = dict(message)
        if message.get('tool_calls'):
            calls = []
            for call in message['tool_calls']:
                function = dict(call['function'])
                if isinstance(function.get('arguments'), str):
                    function['arguments'] = json.loads(function['arguments'])
                calls.append({**call, 'function': function})
            message['tool_calls'] = calls
        out.append(message)
    return out


MODEL_TURN = re.compile(r'<\|turn>model\n')
NEXT_TURN = re.compile(r'<\|turn>')
# What the model generates inside its turn: thoughts, and tool calls followed by the
# <|tool_response> marker that ends its output and hands control to the harness.
GENERATED = re.compile(r'<\|channel>.*?<channel\|>|<\|tool_call>.*?<tool_call\|>(?:<\|tool_response>)?', re.S)


def target_spans(full: str, messages: list[dict]) -> list[tuple[int, int]]:
    """Character spans of model-generated text in the rendered conversation.

    Gemma's template renders the whole tool loop as one model turn, embedding each tool result
    after its call. Narration text is moved after the tool result, away from where the model
    wrote it, so it stays context; a final answer with no tool call is a target.
    """
    spans = []
    for start in MODEL_TURN.finditer(full):
        end_match = NEXT_TURN.search(full, start.end())
        end = end_match.start() if end_match else len(full)
        spans += [(m.start(), m.end()) for m in GENERATED.finditer(full, start.end(), end)]
    last = messages[-1]
    if last['role'] == 'assistant' and not last.get('tool_calls') and (last.get('content') or '').strip():
        closing = full.rfind(last['content'].strip())
        if closing != -1:
            turn_end = full.find('<turn|>', closing)
            spans.append((closing, turn_end + len('<turn|>') if turn_end != -1 else len(full)))
    return spans


def generated_count(message: dict) -> int:
    """How many GENERATED spans an assistant message renders: one per tool call, plus its thought.

    Gemma's template renders a thought only alongside tool calls; a closing answer's thought is
    dropped (that answer is a separate target, added by target_spans).
    """
    calls = len(message.get('tool_calls') or [])
    return calls + int(bool(calls and (message.get('reasoning') or '').strip()))


def render(tokenizer, messages: list[dict], tools: list[dict], max_tokens: int,
           skip_generated: int = 0) -> dict | str:
    """Token ids and a mask of the model's own tokens, or the reason the example can't be used.

    skip_generated leaves the first N generated spans as context only: in a window, the overlap
    steps carried over from the previous window are context, not targets.
    """
    msgs = template_messages(messages)
    full = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=False,
                                         enable_thinking=True)
    spans = target_spans(full, msgs)
    if skip_generated:
        expected = sum(generated_count(m) for m in msgs if m['role'] == 'assistant')
        # Tool-step spans come first; a closing answer may add one more at the end, if it's found.
        if not expected <= len(spans) <= expected + 1:   # unexpected rendering; don't guess
            return 'span_mismatch'
        spans = spans[skip_generated:]
    if not spans:
        return 'no_targets'
    encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded['input_ids']
    if len(ids) > max_tokens:
        return 'too_long'
    mask = [any(start <= a and b <= end for start, end in spans) and b > a for a, b in encoded['offset_mapping']]
    if not any(mask):
        return 'no_targets'
    return {'input_ids': ids, 'mask': mask}


def steps_of(messages: list[dict]) -> tuple[list[dict], list[list[dict]]]:
    """The leading system/user messages, and the rest as steps: one assistant message plus its tool results."""
    head = 0
    while head < len(messages) and messages[head]['role'] != 'assistant':
        head += 1
    steps: list[list[dict]] = []
    for message in messages[head:]:
        if message['role'] == 'assistant' or not steps:
            steps.append([message])
        else:
            steps[-1].append(message)
    return messages[:head], steps


def windows(tokenizer, messages: list[dict], tools: list[dict], max_tokens: int, overlap: int) -> list[dict | str]:
    """Split a run too long to train on whole into windows that each fit in max_tokens.

    The harness compacts the agent's history every 15 tool calls, so the model never saw a long
    run all at once; the rebuilt full transcript is longer than anything it was given. Each
    window is the system and task prompt plus consecutive steps. The first `overlap` steps of
    every window after the first repeat the end of the previous window as context only, so each
    step is a target exactly once.
    """
    head, steps = steps_of(messages)
    out: list[dict | str] = []
    start = 0           # first step that is a target in the current window
    while start < len(steps):
        context = max(0, start - overlap) if start else 0
        end = len(steps)
        while True:
            chunk = head + [m for step in steps[context:end] for m in step]
            skip = sum(generated_count(step[0]) for step in steps[context:start])
            rendered = render(tokenizer, chunk, tools, max_tokens, skip_generated=skip)
            if rendered != 'too_long' or end - start <= 1:
                break
            # Shrink in proportion to the overshoot, at least one step at a time.
            tokens = len(tokenizer(tokenizer.apply_chat_template(
                template_messages(chunk), tools=tools, tokenize=False, enable_thinking=True),
                add_special_tokens=False)['input_ids'])
            keep = int((end - context) * max_tokens * 0.95 / tokens)
            end = max(start + 1, min(end - 1, context + keep))
        out.append(rendered)
        start = end
    return out


def load_examples(path: Path, tokenizer, tools: list[dict], max_tokens: int,
                  overlap: int = 2) -> tuple[list[dict], dict]:
    examples, dropped = [], {'too_long': 0, 'no_targets': 0, 'span_mismatch': 0}
    runs = {'whole': 0, 'windowed': 0}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rendered = render(tokenizer, row['messages'], tools, max_tokens)
        if rendered == 'too_long':
            pieces = windows(tokenizer, row['messages'], tools, max_tokens, overlap)
            runs['windowed'] += 1
        else:
            pieces = [rendered]
            runs['whole'] += 1
        for index, piece in enumerate(pieces):
            if isinstance(piece, str):
                dropped[piece] += 1
                continue
            examples.append({**piece, 'instance_id': row['instance_id'], 'repo': row.get('repo', ''),
                             'window': index, 'windows': len(pieces)})
    dropped['runs'] = runs
    return examples, dropped


def split(examples: list[dict], fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Hold out whole tasks, so the held-out loss is on tasks the adapter never saw."""
    tasks = sorted({e['instance_id'] for e in examples})
    random.Random(seed).shuffle(tasks)
    held = set(tasks[: max(1, int(len(tasks) * fraction))]) if len(tasks) > 10 else set()
    return [e for e in examples if e['instance_id'] not in held], [e for e in examples if e['instance_id'] in held]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'sft' / 'raw_state.jsonl')
    parser.add_argument('--tools', type=Path, help='Tool schemas (default: tools.json next to --data)')
    parser.add_argument('--model', type=Path, default=ROOT / 'models' / 'gemma-4-12b-it')
    parser.add_argument('--out', type=Path, default=ROOT / 'agents' / 'raw_state_sft' / 'adapters' / 'raw_sft')
    parser.add_argument('--log-dir', type=Path, default=ROOT / 'results' / 'train_raw_sft')
    parser.add_argument('--max-tokens', type=int, default=32768,
                        help='Longest training sequence; longer runs are split into windows')
    parser.add_argument('--window-overlap', type=int, default=2,
                        help='Steps repeated as context at the start of each later window')
    parser.add_argument('--min-examples', type=int, default=50)
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--alpha', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--grad-accum', type=int, default=8)
    parser.add_argument('--epochs', type=int, help='Default: 3 below 150 examples, 2 below 400, else 1')
    parser.add_argument('--check-steps', type=int, default=3, help='Micro-steps that must give a finite loss first')
    parser.add_argument('--held-out', type=float, default=0.1)
    parser.add_argument('--time-limit-minutes', type=float, default=420, help='Save and stop before this')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--render-only', action='store_true', help='Render and report the data, then stop')
    parser.add_argument('--max-micro-steps', type=int, help='Stop and save after this many (smoke test)')
    args = parser.parse_args()

    started = time.time()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tools = json.loads((args.tools or args.data.parent / 'tools.json').read_text(encoding='utf-8'))
    examples, dropped = load_examples(args.data, tokenizer, tools, args.max_tokens, args.window_overlap)
    train, held = split(examples, args.held_out, args.seed)
    lengths = sorted(len(e['input_ids']) for e in examples) or [0]
    report = {
        'examples': len(examples), 'dropped': dropped, 'train': len(train), 'held_out': len(held),
        'tasks': len({e['instance_id'] for e in examples}),
        'windows_per_run_max': max((e['windows'] for e in examples), default=0),
        'tokens_median': lengths[len(lengths) // 2], 'tokens_max': lengths[-1],
        'target_tokens': sum(sum(e['mask']) for e in examples),
    }
    print(json.dumps(report, indent=2), flush=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    (args.log_dir / 'data_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if args.render_only:
        return
    if len(examples) < args.min_examples:
        raise SystemExit(f'Only {len(examples)} usable examples (need {args.min_examples}); not training')

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={'': 0},
                                                 attn_implementation='sdpa')
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=LORA_TARGETS, task_type='CAUSAL_LM'))
    model.print_trainable_parameters()
    hf_model = model.get_base_model()
    decoder = hf_model.model          # the text decoder stack, returning hidden states
    lm_head = hf_model.get_output_embeddings()
    text_config = hf_model.config.get_text_config()
    softcap = getattr(text_config, 'final_logit_softcapping', None)

    from torch.utils.checkpoint import checkpoint

    def chunk_loss(hidden_chunk: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = lm_head(hidden_chunk).float()
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return torch.nn.functional.cross_entropy(logits, targets, reduction='sum')

    def example_loss(example: dict) -> torch.Tensor:
        ids = torch.tensor([example['input_ids']], device='cuda')
        mask = torch.tensor(example['mask'], device='cuda')
        hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state[0]
        positions = torch.nonzero(mask[1:]).squeeze(-1)  # hidden at t predicts token t + 1
        total = torch.zeros((), device='cuda', dtype=torch.float32)
        # Recompute each chunk's logits in backward: kept, they'd cost ~5 GB per 1024 targets.
        for chunk in positions.split(1024):
            total = total + checkpoint(chunk_loss, hidden[chunk], ids[0, chunk + 1], use_reentrant=False)
        return total / max(1, positions.numel())

    epochs = args.epochs or (3 if len(train) < 150 else 2 if len(train) < 400 else 1)
    steps = math.ceil(len(train) * epochs / args.grad_accum)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warmup = max(1, steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    log = open(args.log_dir / 'train_log.jsonl', 'w', encoding='utf-8')
    print(f'Training {len(train)} examples for {epochs} epochs, {steps} optimizer steps', flush=True)

    def held_out_loss() -> float | None:
        if not held:
            return None
        model.eval()
        with torch.no_grad():
            value = sum(example_loss(e).item() for e in held) / len(held)
        model.train()
        return value

    rng = random.Random(args.seed)
    micro, step, stopped = 0, 0, False
    model.train()
    for epoch in range(epochs):
        order = list(train)
        rng.shuffle(order)
        if epoch == 0:  # longest first, so a memory problem shows up in the check steps
            longest = max(order, key=lambda e: (len(e['input_ids']), sum(e['mask'])))
            order.remove(longest)
            order.insert(0, longest)
        for example in order:
            loss = example_loss(example)
            if micro < args.check_steps and not torch.isfinite(loss):
                raise SystemExit(f'Loss is {loss.item()} at micro-step {micro}; stopping before the full run')
            (loss / args.grad_accum).backward()
            micro += 1
            if micro == args.check_steps:
                print(f'Check passed: {args.check_steps} finite losses, peak memory '
                      f'{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)
            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
            log.write(json.dumps({'epoch': epoch, 'micro': micro, 'step': step, 'loss': loss.item(),
                                  'tokens': len(example['input_ids'])}) + '\n')
            log.flush()
            if args.max_micro_steps and micro >= args.max_micro_steps:
                print(f'Stopping after {micro} micro-steps (--max-micro-steps)', flush=True)
                stopped = True
                break
            if (time.time() - started) / 60 > args.time_limit_minutes:
                print('Time limit reached: saving the adapter early', flush=True)
                stopped = True
                break
        value = held_out_loss()
        log.write(json.dumps({'epoch': epoch, 'held_out_loss': value}) + '\n')
        print(f'Epoch {epoch}: held-out loss {value}', flush=True)
        if stopped:
            break

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    for extra in args.out.glob('README.md'):
        extra.unlink()
    # vLLM reads target_modules as module names; the weights already name exact layers.
    config_path = args.out / 'adapter_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    config['target_modules'] = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    summary = {**report, 'epochs': epochs, 'optimizer_steps': step, 'stopped_early': stopped,
               'minutes': (time.time() - started) / 60, 'rank': args.rank, 'alpha': args.alpha, 'lr': args.lr,
               'base_model': str(args.model)}
    (args.log_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
