"""Command line for the head-to-head benchmark, a developer tool that is not part of the app. Each stage writes files so every number can be rechecked.

  train    Train the small specialist on the task's training file.
  predict  Answer the sealed test items with one contestant; writes predictions and their sha256.
  score    Reveal the answer key and score one or more prediction files side by side.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .contestants import (AnthropicContestant, ChatCompletionsContestant, ClaudeCliContestant, Prediction,
                          SpecialistContestant, build_prompt)
from .scoring import commit, mcnemar, score
from .tasks import load_task


def _items(task, limit, seed, split='test'):
    items = task.test_items(split)
    if limit:
        rng = random.Random(seed)
        items = sorted(rng.sample(items, min(limit, len(items))), key=lambda item: item.id)
    return items


def _write_predictions(path, header, predictions):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = commit(predictions)
    with path.open('w') as handle:
        handle.write(json.dumps({'header': {**header, 'commit_sha256': digest}}) + '\n')
        for p in predictions:
            handle.write(json.dumps(asdict(p)) + '\n')
    return digest


def _read_predictions(path):
    lines = Path(path).read_text().splitlines()
    header = json.loads(lines[0])['header']
    predictions = [Prediction(**json.loads(line)) for line in lines[1:]]
    if commit(predictions) != header['commit_sha256']:
        raise SystemExit(f'{path}: predictions do not match their committed sha256.')
    return header, predictions


def cmd_train(args):
    from .specialist import train_specialist
    task = load_task(args.task, args.cache)
    model = train_specialist(task)
    saved = model.save(args.out)
    print(json.dumps({'parameters': model.parameters, **saved}, indent=2))


def cmd_predict(args):
    task = load_task(args.task, args.cache)
    items = _items(task, args.limit, args.seed, args.split)
    if args.contestant == 'specialist':
        from .specialist import Specialist
        model = Specialist.load(args.model_dir)
        contestant = SpecialistContestant(model)
        meta = json.loads((Path(args.model_dir) / 'specialist.json').read_text())
        size = (Path(args.model_dir) / 'specialist.pt').stat().st_size
        header = {'contestant': 'specialist', 'name': args.name or 'Specialist', 'parameters': meta['parameters'],
                  'bytes': size, 'offline': True, 'hardware': f'{platform.machine()} CPU, 1 thread'}
        import torch
        torch.set_num_threads(1)
    else:
        if not args.model and args.contestant != 'chat' or args.contestant == 'chat' and not (args.model and args.endpoint):
            raise SystemExit('Name the model with --model (and the endpoint with --endpoint for chat).')
        options = dict(model=args.model, concurrency=args.concurrency, per_label=args.shots, seed=args.seed)
        if args.contestant == 'anthropic':
            contestant = AnthropicContestant(task, **options)
        elif args.contestant == 'claude-cli':
            contestant = ClaudeCliContestant(task, executable=args.claude, **options)
        else:
            contestant = ChatCompletionsContestant(task, endpoint=args.endpoint, **options)
        header = {'contestant': args.contestant, 'name': args.name or args.model, 'model': args.model,
                  'shots_per_label': args.shots, 'offline': False,
                  'prompt_sha256': __import__('hashlib').sha256(build_prompt(task, args.shots, args.seed).encode()).hexdigest()}
    predictions = contestant.predict(items)
    header.update({'task': task.spec.name, 'items': len(items), 'limit': args.limit, 'seed': args.seed,
                   'split': args.split, 'test_sha256': task.fingerprint(args.split),
                   'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds')})
    digest = _write_predictions(args.out, header, predictions)
    print(f'Wrote {len(predictions)} predictions to {args.out} (commit {digest[:12]}).')


def _prices(values):
    prices = {}
    for value in values or []:
        name, _, numbers = value.partition('=')
        parts = [float(x) for x in numbers.split(',')]
        keys = ('input', 'output', 'cache_read', 'cache_write')
        prices[name] = dict(zip(keys, parts, strict=False))
    return prices


def cmd_score(args):
    task = load_task(args.task, args.cache)
    key = task.answer_key(args.split)
    contaminated = set(task.contamination()) if args.split == 'test' else set()
    runs = []
    for path in args.predictions:
        header, predictions = _read_predictions(path)
        if header.get('split', 'test') != args.split or header['test_sha256'] != task.fingerprint(args.split):
            raise SystemExit(f'{path} answered a different {args.split} set.')
        ids = {p.id for p in predictions}
        subset = {i: key[i] for i in ids}
        prices = _prices(args.price).get(header['name'])
        result = score(predictions, subset, task.labels, prices=prices)
        clean = score(predictions, subset, task.labels, exclude=contaminated & ids)
        runs.append({'header': header, 'result': result, 'clean_accuracy': clean['accuracy'], 'ids': sorted(ids)})
    base = runs[0]
    for run in runs[1:]:
        if run['ids'] != base['ids']:
            raise SystemExit('Paired comparison needs every prediction file to answer the same test items.')
        run['vs_first'] = mcnemar(base['result']['_correct'], run['result']['_correct'])
    report = {'split': args.split, 'task': {'name': task.spec.name, 'title': task.spec.title, 'license': task.spec.license,
                       'source': task.spec.source, 'labels': len(task.labels), **{f'{k}_sha256': v for k, v in task.fingerprints().items()},
                       'test_items_also_in_train': len(contaminated)},
              'scored_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
              'runs': [{'header': r['header'], 'clean_accuracy': r['clean_accuracy'], 'vs_first': r.get('vs_first'),
                        **{k: v for k, v in r['result'].items() if not k.startswith('_')}} for r in runs]}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    out.with_suffix('.md').write_text(render_markdown(report))
    print(render_markdown(report))


def render_markdown(report):
    task = report['task']
    split = report.get('split', 'test')
    lines = [f"## {task['title']} ({task['name']}, {split} set)", '',
             f"{task['labels']} labels. Test file sha256 `{task['test_sha256'][:16]}…`. "
             f"{task['test_items_also_in_train']} test messages also appear in the training file; "
             'the clean column leaves them out.', '',
             '| Contestant | Items | Accuracy (95% CI) | Clean accuracy | Macro F1 | p50 latency | Cost / 1,000 | Offline | Size |',
             '| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |']
    for run in report['runs']:
        h = run['header']
        size = f"{h['parameters'] / 1e6:.1f}M params, {h['bytes'] / 1e6:.0f} MB" if h.get('parameters') else 'not disclosed'
        cost = '$0 (local)' if h.get('offline') else (f"${run['cost_usd_per_1000']:.2f}" if run['cost_usd_per_1000'] is not None else 'unpriced')
        low, high = run['accuracy_95ci']
        lines.append(f"| {h['name']} | {run['items']} | {run['accuracy']:.1%} ({low:.1%}–{high:.1%}) | {run['clean_accuracy']:.1%} | "
                     f"{run['macro_f1']:.3f} | {run['latency_ms_p50']:.1f} ms | {cost} | {'yes' if h.get('offline') else 'no'} | {size} |")
    for run in report['runs'][1:]:
        v = run['vs_first']
        lines.append('')
        lines.append(f"{report['runs'][0]['header']['name']} vs {run['header']['name']}: right only for the first on "
                     f"{v['only_a']} items, only for the second on {v['only_b']}; exact McNemar p = {v['p_value']:.3g}.")
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m modelanvil.head_to_head', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', default='banking77')
    parser.add_argument('--cache', default=str(Path.home() / '.cache' / 'modelanvil-head-to-head'))
    sub = parser.add_subparsers(dest='command', required=True)
    train = sub.add_parser('train')
    train.add_argument('--out', required=True)
    predict = sub.add_parser('predict')
    predict.add_argument('--contestant', choices=['specialist', 'anthropic', 'chat', 'claude-cli'], required=True)
    predict.add_argument('--model-dir')
    predict.add_argument('--model')
    predict.add_argument('--endpoint')
    predict.add_argument('--claude', default='claude', help='path to the Claude Code command (claude-cli contestant)')
    predict.add_argument('--name')
    predict.add_argument('--shots', type=int, default=2, help='training examples per label in the prompt')
    predict.add_argument('--concurrency', type=int, default=8)
    predict.add_argument('--limit', type=int, default=0, help='score a fixed random subset (pilot runs)')
    predict.add_argument('--seed', type=int, default=0)
    predict.add_argument('--split', choices=['dev', 'test'], default='test',
                         help='dev = held-out training messages, for choosing a prompt before touching test')
    predict.add_argument('--out', required=True)
    scorer = sub.add_parser('score')
    scorer.add_argument('predictions', nargs='+')
    scorer.add_argument('--price', action='append', help='NAME=input,output,cache_read,cache_write in USD per million tokens')
    scorer.add_argument('--split', choices=['dev', 'test'], default='test')
    scorer.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    {'train': cmd_train, 'predict': cmd_predict, 'score': cmd_score}[args.command](args)


if __name__ == '__main__':
    sys.exit(main())
