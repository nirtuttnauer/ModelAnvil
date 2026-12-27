"""Fixed benchmark: LoRA adapters trained on separate computers and merged, against central training.

An experiment outside the app. Each "computer" gets its own share
of the training data and never sees the others' rows. Every round, all computers start from the
same adapter, train on their share in parallel, and the adapters are merged (weighted by share
size) into the next round's starting adapter. The merged model is scored on a held-out set that
no computer trained on, next to one central run that trained on all the data.

Two budgets are compared with the central run's S optimizer steps:
- same-work: every computer does S/N steps in total (the same total compute; about N× less wall-clock).
- same-time: every computer does S steps in total (N× the compute, the same wall-clock as central).

Two data splits: iid (rows dealt at random) and skewed (each computer only has one slice of the task).

Usage (needs torch, transformers, peft, safetensors, tokenizers):
    python experiments/federated-adapters/check.py tiny <new work dir>
    python experiments/federated-adapters/check.py <hugging face model dir> <new work dir> --steps 60 --devices 2
Every "computer" is a trainer process on this machine.
Writes <work dir>/results.json and prints a table. Scores: answer-token accuracy (%) and loss.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
import federated  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('model', help='a Hugging Face model directory, or "tiny" for a random 2-layer test model')
parser.add_argument('work')
parser.add_argument('--steps', type=int, default=120, help='optimizer steps of the central run')
parser.add_argument('--devices', type=int, default=3, help='how many computers share the data')
parser.add_argument('--rounds', type=int, default=4)
parser.add_argument('--methods', default='fedavg,svd,exact', help='exact: rank-keeping merges, exact last merge')
parser.add_argument('--splits', default='iid,skewed')
parser.add_argument('--budgets', default='same-work,same-time')
parser.add_argument('--seed', type=int, default=7)
args = parser.parse_args()
WORK = Path(args.work).resolve()
if WORK.exists() and any(WORK.iterdir()):
    raise SystemExit('Use a new, empty work directory.')
WORK.mkdir(parents=True, exist_ok=True)
CPUS = os.cpu_count() or 2
os.environ.setdefault('MODELANVIL_HOME', str(WORK / 'home'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'modelanvil.settings')
(WORK / 'home').mkdir(exist_ok=True)
import django  # noqa: E402

django.setup()


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


# ----------------------------------------------------------------------------- data and model

def tiny_rows(count, rng, starts):
    """Continue a counting sequence (token ids). Each row starts somewhere in ``starts``."""
    rows = []
    for _ in range(count):
        start = rng.choice(starts)
        ids = [3 + (start + k) % 240 for k in range(rng.randint(8, 24))]
        prompt = rng.randint(2, len(ids) // 2)
        rows.append({'token_ids': ids, 'labels': [-100] * prompt + ids[prompt:], 'group': start * args.devices // 240})
    return rows


def text_rows(count, rng, tokenizer, ops):
    rows = []
    for _ in range(count):
        a, b, op = rng.randint(10, 99), rng.randint(10, 99), rng.choice(ops)
        value = {'plus': a + b, 'minus': a - b, 'times': a * b}[op]
        prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': f'What is {a} {op} {b}?'}], add_generation_prompt=True,
                                               tokenize=False)
        p_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
        a_ids = tokenizer(f'{value}' + (tokenizer.eos_token or ''), add_special_tokens=False)['input_ids']
        rows.append({'token_ids': p_ids + a_ids, 'labels': [-100] * len(p_ids) + a_ids, 'group': ['plus', 'minus', 'times'].index(op)})
    return rows


def build_data():
    rng = random.Random(0)  # the benchmark data never changes
    if args.model == 'tiny':
        from modelanvil.runners.training.test_scale_runtime import tiny_model
        model = tiny_model(WORK / 'model')
        train = tiny_rows(720, rng, list(range(240)))
        validation = tiny_rows(120, random.Random(1), list(range(240)))
        pad = 0
    else:
        from transformers import AutoTokenizer
        source = Path(args.model).resolve()
        model = WORK / 'model'
        model.symlink_to(source, target_is_directory=True)
        tokenizer = AutoTokenizer.from_pretrained(str(source))
        train = text_rows(900, rng, tokenizer, ['plus', 'minus', 'times'])
        validation = text_rows(150, random.Random(1), tokenizer, ['plus', 'minus', 'times'])
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    return model, train, validation, pad


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps({'token_ids': r['token_ids'], 'labels': r['labels']}) + '\n' for r in rows))
    return path


def shares(rows, split):
    if split == 'iid':
        shuffled = rows[:]
        random.Random(3).shuffle(shuffled)
        return [shuffled[k::args.devices] for k in range(args.devices)]
    groups = sorted({r['group'] for r in rows})
    return [[r for r in rows if groups.index(r['group']) % args.devices == k] for k in range(args.devices)]


SETTINGS = {'method': 'lora', 'precision': 'fp32', 'learning_rate': 3e-3, 'weight_decay': 0.0, 'optimizer': 'adamw',
            'micro_batch_size': 4, 'gradient_accumulation_steps': 1, 'sequence_length': 128, 'packing': True,
            'gradient_checkpointing': False, 'chunked_loss': True, 'warmup_steps': 0, 'scheduler': 'constant',
            'max_grad_norm': 1.0, 'strategy': 'single', 'devices': 1, 'attention': 'sdpa',
            'lora': {'r': 8, 'alpha': 16, 'dropout': 0.0, 'target_modules': 'all-linear'}}


def spec_for(name, train_path, steps, init=None):
    output = WORK / 'runs' / name
    spec = {'mode': 'train', 'model_dir': str(MODEL), 'train_path': str(train_path), 'validation_path': None, 'output_dir': str(output),
            'backend': 'cpu' if os.environ.get('ANVIL_BACKEND', 'cpu') == 'cpu' else os.environ['ANVIL_BACKEND'],
            'seed': args.seed, 'total_steps': steps, 'start_step': 0, 'checkpoint_every': steps, 'pad_token_id': PAD,
            'settings': SETTINGS}
    if init:
        spec['init_adapter_dir'] = str(init)
    return spec


# ----------------------------------------------------------------------------- computers

class Here:
    """A computer simulated by a trainer process on this machine."""
    name = 'this computer'

    def __init__(self, threads):
        self.threads = threads

    def run(self, spec):
        path = Path(spec['output_dir']).with_suffix('.spec.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(spec))
        env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': str(self.threads), 'MKL_NUM_THREADS': str(self.threads)}
        result = subprocess.run([sys.executable, str(HERE / 'trainer_from_adapter.py'), str(path)], capture_output=True, text=True, env=env)
        if result.returncode:
            raise RuntimeError(result.stderr[-2000:])
        return Path(spec['output_dir']) / f'step-{spec["total_steps"]:07d}'


# ----------------------------------------------------------------------------- scoring

def score(adapter):
    """Answer-token accuracy (%) and mean loss of base + adapter on the held-out rows."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(CPUS)
    base = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.float32, local_files_only=True, use_safetensors=True)
    model = PeftModel.from_pretrained(base, str(adapter)) if adapter else base
    model.eval()
    right = total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for row in VALIDATION:
            ids = torch.tensor([row['token_ids']])
            logits = model(input_ids=ids).logits[0, :-1]
            labels = torch.tensor(row['labels'][1:])
            keep = labels != -100
            right += int((logits[keep].argmax(-1) == labels[keep]).sum())
            total += int(keep.sum())
            loss_sum += float(torch.nn.functional.cross_entropy(logits[keep], labels[keep], reduction='sum'))
    return {'accuracy': round(100.0 * right / total, 2), 'loss': round(loss_sum / total, 4)}


def per_round_steps(budget):
    per_device = args.steps // args.devices if budget == 'same-work' else args.steps
    if per_device % args.rounds:
        raise SystemExit(f'{per_device} steps per computer do not split into {args.rounds} rounds; change --steps or --rounds.')
    return per_device // args.rounds


def federated_run(split, budget, method, computers, share_paths):
    steps = per_round_steps(budget)
    adapter, wall, history = None, 0.0, []
    for round_ in range(1, args.rounds + 1):
        name = f'{split}-{budget}-{method}-r{round_}'
        results, errors = [None] * len(computers), []

        def work(k, name=name, adapter=adapter, results=results, errors=errors):
            try:
                results[k] = computers[k].run(spec_for(f'{name}-c{k}', share_paths[k], steps, adapter))
            except Exception as exc:  # noqa: BLE001 - reported below
                errors.append(f'computer {k + 1}: {exc}')

        started = time.time()
        threads = [threading.Thread(target=work, args=(k,)) for k in range(len(computers))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise SystemExit('\n'.join(errors))
        merged = WORK / 'merged' / name
        # 'exact' grows the rank N-fold, and training from a stacked adapter is unstable, so
        # earlier rounds use the rank-keeping merge and only the final merge is exact.
        how = 'svd' if method == 'exact' and round_ < args.rounds else method
        federated.merge(results, [len(s) for s in SHARES[split]], merged, method=how)
        wall += time.time() - started
        adapter = merged
        history.append(score(merged))
    return {'split': split, 'budget': budget, 'method': method, 'steps_per_round_per_computer': steps,
            'wall_seconds': round(wall, 1), 'rounds': history, **history[-1]}


if __name__ == '__main__':
    MODEL, TRAIN, VALIDATION, PAD = build_data()
    computers = [Here(max(1, CPUS // args.devices)) for _ in range(args.devices)]
    log(f'{args.devices} computers, {args.rounds} rounds, central run {args.steps} steps')
    results = {'model': args.model, 'settings': SETTINGS, 'devices': args.devices, 'rounds': args.rounds, 'central_steps': args.steps,
               'computers': [c.name for c in computers], 'train_rows': len(TRAIN), 'validation_rows': len(VALIDATION), 'runs': []}
    results['base'] = score(None)
    log(f'base model: {results["base"]}')
    started = time.time()
    adapter = Here(CPUS).run(spec_for('central', write(WORK / 'data' / 'train.jsonl', TRAIN), args.steps))
    results['central'] = {**score(adapter), 'wall_seconds': round(time.time() - started, 1)}
    log(f'central: {results["central"]}')
    SHARES = {split: shares(TRAIN, split) for split in args.splits.split(',')}
    for split in SHARES:
        paths = [write(WORK / 'data' / split / f'computer-{k + 1}.jsonl', rows) for k, rows in enumerate(SHARES[split])]
        results.setdefault('shares', {})[split] = [len(rows) for rows in SHARES[split]]
        for budget in args.budgets.split(','):
            for method in args.methods.split(','):
                row = federated_run(split, budget, method, computers, paths)
                row['gap_points'] = round(results['central']['accuracy'] - row['accuracy'], 2)
                results['runs'].append(row)
                log(f'{split:7} {budget:9} {method:6} accuracy {row["accuracy"]:6.2f} loss {row["loss"]:.4f} '
                    f'gap {row["gap_points"]:+.2f} points, {row["wall_seconds"]} s')
                (WORK / 'results.json').write_text(json.dumps(results, indent=1))
    (WORK / 'results.json').write_text(json.dumps(results, indent=1))
    print(f'\ncentral: accuracy {results["central"]["accuracy"]} loss {results["central"]["loss"]} ({results["central"]["wall_seconds"]} s)')
    print(f'{"split":8}{"budget":11}{"method":8}{"accuracy":>9}{"loss":>9}{"gap":>8}')
    for row in results['runs']:
        print(f'{row["split"]:8}{row["budget"]:11}{row["method"]:8}{row["accuracy"]:9.2f}{row["loss"]:9.4f}{row["gap_points"]:+8.2f}')
