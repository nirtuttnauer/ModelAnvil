"""Real-hardware check for the any-model trainer on an Apple GPU.

Runs the trainer subprocess directly (no server) in a venv with requirements.gpu.txt installed.
Usage: python scripts/scale_training_check.py <hugging face model dir> <work dir>   (ANVIL_BACKEND=cpu for a smoke test)
Writes <work_dir>/results.json and prints one summary line per run.
"""
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / 'modelanvil' / 'runners' / 'training' / 'scale'
sys.path.insert(0, str(HERE))
import planner  # noqa: E402

MODEL, WORK = Path(sys.argv[1]), Path(sys.argv[2])
WORK.mkdir(parents=True, exist_ok=True)
GIB = 1024 ** 3
BACKEND = os.environ.get('ANVIL_BACKEND', 'mps')  # cpu only for a smoke test


def build_data():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    rng = random.Random(0)
    rows = []
    for _ in range(600):
        a, b = rng.randint(10, 999), rng.randint(10, 999)
        op = rng.choice(['plus', 'minus', 'times'])
        value = a + b if op == 'plus' else a - b if op == 'minus' else a * b
        filler = ' '.join(rng.choice(['please', 'kindly', 'quickly', 'now', 'carefully']) for _ in range(rng.randint(20, 120)))
        messages = [{'role': 'user', 'content': f'{filler}. What is {a} {op} {b}? Answer with the number and a short check.'}]
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        answer = f'{value}. Check: {a} {op} {b} = {value}.<|im_end|>\n'
        p_ids = tok(prompt, add_special_tokens=False)['input_ids']
        a_ids = tok(answer, add_special_tokens=False)['input_ids']
        rows.append({'token_ids': p_ids + a_ids, 'labels': [-100] * len(p_ids) + a_ids})
    (WORK / 'train.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows[:560]))
    (WORK / 'validation.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows[560:]))
    lengths = [len(r['token_ids']) for r in rows]
    return {'rows': len(rows), 'mean_tokens': sum(lengths) / len(lengths), 'max_tokens': max(lengths),
            'pad_token_id': tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id}


def settings(**changes):
    base = {'method': 'lora', 'precision': 'bf16', 'learning_rate': 2e-4, 'weight_decay': 0.0, 'optimizer': 'adamw',
            'micro_batch_size': 2, 'gradient_accumulation_steps': 4, 'sequence_length': 1024, 'packing': True,
            'gradient_checkpointing': True, 'chunked_loss': True, 'warmup_steps': 3, 'scheduler': 'cosine',
            'max_grad_norm': 1.0, 'strategy': 'single', 'devices': 1, 'attention': 'sdpa',
            'lora': {'r': 16, 'alpha': 32, 'dropout': 0.0, 'target_modules': 'all-linear'}}
    if BACKEND == 'cpu':
        base['precision'] = 'fp32'
    base.update(changes)
    return base


def plan(s, memory):
    config = json.loads((MODEL / 'config.json').read_text())
    p = planner.Settings(method=s['method'], precision=s['precision'], micro_batch=s['micro_batch_size'], sequence=s['sequence_length'],
                         gradient_checkpointing=s['gradient_checkpointing'], rank=s['lora']['r'], chunked_loss=s['chunked_loss'])
    result = planner.check(config, p, backend=BACKEND, memory_bytes=memory)
    speed = planner.tokens_per_second(planner.shape_from_config(config), p, BACKEND, 1)
    return {'total_bytes': result['total_bytes'], 'parts': result['parts'], 'status': result['fit']['status'],
            'usable_bytes': result['fit']['usable_bytes'], 'tokens_per_second': speed}


def run(name, s, steps, every, resume=None, start=0, output=None):
    output = output or WORK / name
    spec = {'model_dir': str(MODEL), 'train_path': str(WORK / 'train.jsonl'), 'validation_path': str(WORK / 'validation.jsonl'),
            'output_dir': str(output), 'backend': BACKEND, 'seed': 7, 'total_steps': steps, 'start_step': start,
            'checkpoint_every': every, 'pad_token_id': DATA['pad_token_id'], 'settings': s}
    if resume:
        spec['resume_dir'] = str(resume)
    path = WORK / f'{name}.spec.json'
    path.write_text(json.dumps(spec))
    env = {**os.environ, 'PYTORCH_ENABLE_MPS_FALLBACK': '0', 'TOKENIZERS_PARALLELISM': 'false'}
    started = time.time()
    proc = subprocess.run([sys.executable, str(HERE / 'trainer.py'), str(path)], capture_output=True, text=True, env=env)
    events = [json.loads(line[len('@@modelanvil '):]) for line in proc.stdout.splitlines() if line.startswith('@@modelanvil ')]
    steps_ = [e for e in events if e.get('event') == 'step']
    result = {'name': name, 'returncode': proc.returncode, 'wall_seconds': time.time() - started,
              'losses': [round(e['loss'], 6) for e in steps_],
              'validation': [e.get('validation_loss') for e in events if e.get('event') in ('validation',)]
              + [e['metrics'].get('validation_loss') for e in events if e.get('event') == 'checkpoint'],
              'peak_bytes': max((e.get('peak_allocated_bytes') or 0) for e in steps_) if steps_ else None,
              'tokens_per_second_median': sorted(e['tokens_per_second'] for e in steps_[2:])[len(steps_[2:]) // 2] if len(steps_) > 3 else None,
              'seconds_per_step_median': sorted(e['engine_wall_seconds'] for e in steps_[2:])[len(steps_[2:]) // 2] if len(steps_) > 3 else None,
              'tokens_per_step': steps_[-1]['training_pairs'] if steps_ else None,
              'failed': [e for e in events if e.get('event') == 'failed'], 'stderr_tail': proc.stderr[-3000:] if proc.returncode else ''}
    print(name, 'rc', proc.returncode, 'peak GiB', round((result['peak_bytes'] or 0) / GIB, 2), 'tok/s', result['tokens_per_second_median'],
          'loss', result['losses'][:1], '->', result['losses'][-1:], flush=True)
    return result


if __name__ == '__main__':
    import torch
    memory = int(torch.mps.recommended_max_memory()) if BACKEND == 'mps' else 16 * GIB
    DATA = build_data()
    results = {'device': {'recommended_max_memory_bytes': memory, 'torch': torch.__version__}, 'data': DATA, 'runs': []}
    configs = [
        ('lora-mb2-seq1024', settings(), 30, 15),
        ('lora-mb4-seq2048', settings(micro_batch_size=4, sequence_length=2048, gradient_accumulation_steps=2), 8, 8),
        ('lora-mb2-seq1024-no-checkpointing', settings(gradient_checkpointing=False), 8, 8),
        ('full-mb1-seq1024', settings(method='full', learning_rate=1e-5, micro_batch_size=1, gradient_accumulation_steps=4), 6, 6),
    ]
    for name, s, steps, every in configs:
        entry = {'settings': s, 'plan': plan(s, memory)}
        entry.update(run(name, s, steps, every))
        results['runs'].append(entry)
        (WORK / 'results.json').write_text(json.dumps(results, indent=1))
    # Resume: continue the first run from its step-15 checkpoint and compare steps 16-30.
    first = results['runs'][0]
    resumed = run('lora-resume-from-15', settings(), 30, 15, resume=WORK / 'lora-mb2-seq1024' / 'step-0000015', start=15,
                  output=WORK / 'lora-resumed')
    results['resume'] = {'original_16_30': first['losses'][15:], 'resumed_16_30': resumed['losses'],
                         'max_abs_difference': max((abs(a - b) for a, b in zip(first['losses'][15:], resumed['losses'], strict=False)), default=None),
                         'returncode': resumed['returncode'], 'stderr_tail': resumed['stderr_tail']}
    (WORK / 'results.json').write_text(json.dumps(results, indent=1))
    print('resume max abs diff', results['resume']['max_abs_difference'])
