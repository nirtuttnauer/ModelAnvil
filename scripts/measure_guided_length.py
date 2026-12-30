#!/usr/bin/env python3
"""Measure how long one guided training example may be on this computer's GPU.

For each model and length it trains with the app's own update step, saves the trained weights, loads them back and
compares every byte. Each run is a separate process, so one length can't use memory another one left behind. It reads
the model folders and writes only the report and temporary files; it opens no database and downloads nothing.

    python scripts/measure_guided_length.py --small FOLDER --large FOLDER --output docs/engineering/verification/NAME/report.json

``modelanvil/runners/training/gpu_envelope.py`` turns the report into the limit people see. It makes no claim about quality.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
STEPS = 4


def runtime(home):
    """The app's trainer, set up with an empty throwaway home so nothing of an installation is read or changed."""
    os.environ.update(DJANGO_SETTINGS_MODULE='modelanvil.settings', MODELANVIL_HOME=str(home))
    sys.path.insert(0, str(ROOT))
    import django
    django.setup()
    from modelanvil.runners.training import hf_runtime
    return hf_runtime


class Peak:
    """The most GPU memory this process held, read every few milliseconds where the GPU keeps no record of it."""
    def __init__(self, backend):
        import torch
        self.value, self._stop, self._torch, self.backend = 0, threading.Event(), torch, backend
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def read(self):
        if self.backend == 'mps':
            return self._torch.mps.driver_allocated_memory()
        if self.backend == 'cpu':
            import resource
            used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return used if platform.system() == 'Darwin' else used * 1024
        return self._torch.cuda.max_memory_reserved()

    def _watch(self):
        while not self._stop.wait(0.005):
            self.value = max(self.value, self.read())

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        self.value = max(self.value, self.read())


def examples(tokens, count, seed):
    """Made-up examples of exactly this length."""
    import torch
    generator = torch.Generator().manual_seed(seed)
    return [{'sample_id': f'length-probe-{seed}-{i}', 'token_ids': torch.randint(100, 40000, (tokens,), generator=generator).tolist()} for i in range(count)]


@contextlib.contextmanager
def watching(model, tokens, device):
    """The view inside a training, which scores several examples at once and copies the trained weights. Its rows go nowhere:
    this script has no database. Gives the watcher and the kinds of rows it wanted to keep."""
    from modelanvil.runners.training.inside import WATCHED, Inside
    kept = []
    rows = MagicMock()
    rows.all_objects.filter.return_value.first.return_value = None
    rows.all_objects.update_or_create.side_effect = lambda **row: kept.append((row['kind'], row['defaults']['payload'])) or (None, True)
    run = SimpleNamespace(current_step=0, total_steps=STEPS, tenant_id=None)
    with patch('modelanvil.runners.models.TrainingInsight', rows):
        # Not alive: a look stops after its first rows, when it has already held all the memory it will hold.
        yield Inside(run, model, examples(tokens, WATCHED['train'], tokens + 1), examples(tokens, WATCHED['held'], tokens + 2), device,
                     alive=lambda: False, share=0.05), kept


def one_run(folder, large, tokens, device_name):
    """Train a few steps at one length, save, reload and compare. Returns the measurements."""
    with tempfile.TemporaryDirectory(prefix='modelanvil-length-') as scratch:
        scratch = Path(scratch)
        (scratch / 'home').mkdir()
        hf = runtime(scratch / 'home')
        import torch
        from safetensors.torch import load_file
        hf.require_packages()
        staged = scratch / 'model'
        staged.mkdir()
        expected = hf.LARGE_GUIDED_FILE_HASHES if large else hf.GUIDED_FILE_HASHES
        for name in expected:
            try:
                os.link(folder / name, staged / name)
            except OSError:
                shutil.copyfile(folder / name, staged / name)
        # PyTorch names tensors on this GPU mps:0, and the trainer compares the names.
        device, backend = torch.device('mps:0' if device_name == 'mps' else device_name), device_name.split(':')[0]
        if backend == 'mps':
            torch.mps.set_per_process_memory_fraction(hf.MPS_MEMORY_FRACTION)
        recipe = 'lora_adapter' if large else 'full_sft'
        source = hf.LARGE_GUIDED_SOURCE if large else hf.GUIDED_SOURCE
        options = {**hf.OPTIMIZER, **({'learning_rate': hf.CONTRACT['large_guided_learning_rate']} if large else {})}
        with Peak(backend) as peak, hf.deterministic_updates() if backend != 'cpu' else contextlib.nullcontext():
            model = hf._recipe_model(staged, recipe, 42, training=True, source=source, adapter=hf.GUIDED_LORA if large else None).to(device)
            trainable = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable, lr=options['learning_rate'], betas=(options['beta1'], options['beta2']),
                                          eps=options['epsilon'], weight_decay=options['weight_decay'], foreach=False)
            [sample] = examples(tokens, 1, tokens)
            hf._validation_loss(model, [sample], device)
            seconds, losses = [], []
            with watching(model, tokens, device) as (inside, kept):
                for step in range(1, STEPS + 1):
                    metrics = hf._run_update_step(model, optimizer, trainable, sample, device, backend, None, None,
                                                  SimpleNamespace(recipe_type=recipe), {}, step, inside, step == STEPS)
                    seconds.append(metrics['engine_wall_seconds'])
                    losses.append(metrics['loss'])
                inside._try_look(STEPS, 5)
                if not inside.on or inside.misses:
                    raise SystemExit('The view inside the training failed, so its memory was not measured.')
                looked = 'measured' if any(kind == 'look' for kind, _ in kept) else inside.start['landscape']
            hf._validation_loss(model, [sample], device)
            saved = scratch / 'saved'
            model.save_pretrained(str(saved), safe_serialization=True, **({'save_embedding_layers': False} if large else {}))
        name = 'adapter_model.safetensors' if large else 'model.safetensors'
        reloaded = load_file(str(saved / name))
        if large:
            from peft import get_peft_model_state_dict
            trained = get_peft_model_state_dict(model, save_embedding_layers=False)
        else:
            trained = model.state_dict()
        same = bool(reloaded) and all(torch.equal(value, trained[key].detach().cpu()) for key, value in reloaded.items())
        if not same or not losses[-1] < losses[0]:
            raise SystemExit('The saved model differs from the trained one, or training did not lower the loss.')
        return {'peak_bytes': peak.value, 'inside_view': looked, 'seconds_per_step': round(sorted(seconds)[len(seconds) // 2], 3), 'loss': [round(x, 4) for x in losses]}


def host_memory():
    if platform.system() == 'Darwin':
        return int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True, check=True).stdout)
    return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def measure(models, lengths, runs, device):
    measured = {}
    for name, folder in models.items():
        rows = []
        for tokens in sorted(lengths):
            results, failure = [], None
            for number in range(1, runs + 1):
                done = subprocess.run([sys.executable, __file__, '--one', name, str(folder), str(tokens), '--device', device], capture_output=True, text=True)
                if done.returncode:
                    failure = (done.stderr.strip().splitlines() or ['no message'])[-1][:300]
                    break
                results.append(json.loads(done.stdout.strip().splitlines()[-1]))
                print(f'{name} {tokens} tokens, run {number}: {results[-1]["peak_bytes"] / 1024**3:.2f} GiB, {results[-1]["seconds_per_step"]} s a step', file=sys.stderr, flush=True)
            rows.append({'tokens': tokens, 'runs': len(results), 'failures': int(failure is not None), 'failure': failure,
                         'recovery': 'saved_file_reload' if results else None, 'inside_view': sorted({r['inside_view'] for r in results}), 'peak_bytes': max((r['peak_bytes'] for r in results), default=0),
                         'seconds_per_step': sorted(r['seconds_per_step'] for r in results)[len(results) // 2] if results else None})
            if failure:
                print(f'{name} {tokens} tokens failed: {failure}', file=sys.stderr, flush=True)
                break
        measured[name] = {'weights_sha256': sha256(folder / 'model.safetensors'), 'lengths': [row for row in rows if row['peak_bytes']],
                          'failed': [row for row in rows if not row['peak_bytes']]}
    return measured


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--small', type=Path, help='Folder of SmolLM2-135M-Instruct')
    parser.add_argument('--large', type=Path, help='Folder of SmolLM2-1.7B-Instruct')
    parser.add_argument('--lengths', type=int, nargs='+', default=[128, 256, 512, 1024])
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--one', nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.one:
        name, folder, tokens = args.one
        print(json.dumps(one_run(Path(folder), name == '1.7b', int(tokens), args.device)))
        return 0
    models = {name: folder for name, folder in (('135m', args.small), ('1.7b', args.large)) if folder}
    if not models or not args.output:
        parser.error('Name at least one model folder and the output file.')
    import importlib.metadata
    packages = {name: importlib.metadata.version(name).split('+')[0] for name in ('torch', 'transformers', 'safetensors', 'tokenizers')}
    started = time.time()
    report = {'profile': 'modelanvil.smollm2-gpu-sft.v1', 'backend': args.device.split(':')[0], 'packages': packages,
              'machine': {'system': platform.platform(), 'processor': platform.processor(), 'memory_bytes': host_memory()},
              'steps_per_run': STEPS, 'models': measure(models, args.lengths, args.runs, args.device),
              'minutes': round((time.time() - started) / 60, 1),
              'scope': 'Memory, time and saved files on random tokens. It says nothing about how good a model gets.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    return int(any(row['failures'] for model in report['models'].values() for row in model['lengths'] + model['failed']))


if __name__ == '__main__':
    raise SystemExit(main())
