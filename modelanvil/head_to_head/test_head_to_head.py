import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from modelanvil.head_to_head import FLAG, enabled, require_enabled
from modelanvil.head_to_head.__main__ import _read_predictions, _write_predictions, main, render_markdown
from modelanvil.head_to_head.contestants import (AnthropicContestant, ClaudeCliContestant, Prediction, build_prompt,
                                                 few_shot_examples, parse_label)
from modelanvil.head_to_head.scoring import commit, macro_f1, mcnemar, score
from modelanvil.head_to_head.tasks import Task, TaskSpec

LABELS = ['card_arrival', 'lost_or_stolen_card', 'top_up_failed']
TRAIN = [(f'where is my new card {i}', 'card_arrival') for i in range(10)] + \
        [(f'someone stole my card {i}', 'lost_or_stolen_card') for i in range(10)] + \
        [(f'my top up did not work {i}', 'top_up_failed') for i in range(10)]
TEST = [('where is my new card 3', 'card_arrival'), ('my wallet was stolen', 'lost_or_stolen_card'),
        ('top up keeps failing', 'top_up_failed')]


def make_task(directory):
    spec = TaskSpec(name='toy', title='Toy routing', description='Route a toy message.', license='CC0',
                    source='https://example.invalid', files={'train': 'https://example.invalid/train.csv',
                                                             'test': 'https://example.invalid/test.csv'})
    for role, rows in (('train', TRAIN), ('test', TEST)):
        path = Path(directory) / 'toy' / f'{role}.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['text', 'category'])
            writer.writerows(rows)
    return Task(spec, Path(directory), pins={})


class FlagTests(unittest.TestCase):
    def test_off_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(enabled())
            with self.assertRaises(SystemExit):
                require_enabled()
            with self.assertRaises(SystemExit):
                main(['score', 'x.jsonl', '--out', 'r.json'])

    def test_on_with_flag(self):
        with mock.patch.dict(os.environ, {FLAG: '1'}):
            self.assertTrue(enabled())


class TaskTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.task = make_task(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_test_items_carry_no_labels(self):
        items = self.task.test_items()
        self.assertEqual(len(items), 3)
        self.assertFalse(hasattr(items[0], 'label'))

    def test_split_is_stratified_and_never_uses_test(self):
        train, dev = self.task.split_train(dev_fraction=0.2)
        self.assertEqual(len(dev), 6)
        self.assertEqual(sorted({e.label for e in dev}), LABELS)
        test_texts = {t for t, _ in TEST}
        self.assertFalse(test_texts & {e.text for e in train + dev} - {'where is my new card 3'})
        self.assertTrue(all(e.id.startswith('train-') for e in train + dev))

    def test_dev_split_comes_from_training_file(self):
        items = self.task.test_items('dev')
        self.assertTrue(items and all(item.id.startswith('train-') for item in items))
        self.assertEqual(set(self.task.answer_key('dev')), {item.id for item in items})
        self.assertNotEqual(self.task.fingerprint('dev'), self.task.fingerprint('test'))

    def test_contamination_found(self):
        self.assertEqual(len(self.task.contamination()), 1)

    def test_pinned_hash_mismatch_refused(self):
        with self.assertRaises(ValueError):
            Task(self.task.spec, Path(self.tmp.name), pins={'test': '0' * 64})

    def test_prompt_lists_labels_and_only_training_examples(self):
        prompt = build_prompt(self.task, per_label=2)
        for label in LABELS:
            self.assertIn(f'- {label}', prompt)
        self.assertNotIn('my wallet was stolen', prompt)
        self.assertEqual(len(few_shot_examples(self.task, per_label=2)), 6)


class ParseTests(unittest.TestCase):
    def test_variants(self):
        self.assertEqual(parse_label('card_arrival', LABELS), 'card_arrival')
        self.assertEqual(parse_label('Intent: top_up_failed\n', LABELS), 'top_up_failed')
        self.assertEqual(parse_label('`lost_or_stolen_card`.', LABELS), 'lost_or_stolen_card')
        self.assertEqual(parse_label('lost or stolen card', LABELS), 'lost_or_stolen_card')
        self.assertIsNone(parse_label('no idea', LABELS))


class ScoringTests(unittest.TestCase):
    def test_commit_detects_tampering(self):
        predictions = [Prediction(id='a', label='x'), Prediction(id='b', label='y')]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'p.jsonl'
            _write_predictions(path, {'name': 'n'}, predictions)
            self.assertEqual(_read_predictions(path)[0]['commit_sha256'], commit(predictions))
            lines = path.read_text().splitlines()
            lines[1] = lines[1].replace('"x"', '"y"')
            path.write_text('\n'.join(lines))
            with self.assertRaises(SystemExit):
                _read_predictions(path)

    def test_mcnemar_and_f1(self):
        self.assertEqual(mcnemar([True] * 10, [False] * 10)['only_a'], 10)
        self.assertLess(mcnemar([True] * 10, [False] * 10)['p_value'], 0.01)
        self.assertEqual(mcnemar([True, False], [True, False])['p_value'], 1.0)
        self.assertAlmostEqual(macro_f1([('a', 'a'), ('b', 'b')], ['a', 'b']), 1.0)

    def test_score_needs_every_item_and_prices_cost(self):
        key = {'1': 'a', '2': 'b'}
        with self.assertRaises(ValueError):
            score([Prediction(id='1', label='a')], key, ['a', 'b'])
        usage = {'input_tokens': 1000, 'output_tokens': 10, 'cache_read_tokens': 0, 'cache_write_tokens': 0}
        result = score([Prediction(id='1', label='a', usage=usage), Prediction(id='2', label='a', usage=usage)],
                       key, ['a', 'b'], prices={'input': 1.0, 'output': 10.0})
        self.assertEqual(result['accuracy'], 0.5)
        self.assertEqual(result['cost_usd_per_1000'], 1.1)

    def test_markdown_report(self):
        run = {'header': {'name': 'Small', 'offline': True, 'parameters': 1e6, 'bytes': 4e6}, 'items': 2,
               'accuracy': 0.5, 'accuracy_95ci': [0.0, 1.0], 'clean_accuracy': 0.5, 'macro_f1': 0.33,
               'latency_ms_p50': 0.1, 'cost_usd_per_1000': None, 'vs_first': None}
        big = {**run, 'header': {'name': 'Big', 'offline': False}, 'cost_usd_per_1000': 2.0,
               'vs_first': {'only_a': 1, 'only_b': 0, 'p_value': 1.0}}
        text = render_markdown({'task': {'title': 'T', 'name': 't', 'labels': 2, 'test_sha256': 'ab' * 32,
                                         'test_items_also_in_train': 0}, 'runs': [run, big]})
        self.assertIn('| Small | 2 | 50.0%', text)
        self.assertIn('$2.00', text)
        self.assertIn('McNemar', text)


class AnthropicContestantTests(unittest.TestCase):
    def test_sends_cached_prompt_and_parses_reply(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = make_task(tmp)
            contestant = AnthropicContestant(task, api_key='test-key', model='some-model', concurrency=2)
            reply = {'content': [{'type': 'text', 'text': 'top_up_failed'}],
                     'usage': {'input_tokens': 12, 'output_tokens': 3, 'cache_read_input_tokens': 400}}
            with mock.patch.object(contestant, '_post', return_value=reply) as post:
                predictions = contestant.predict(task.test_items())
            body = post.call_args.args[2]
            self.assertEqual(body['system'][0]['cache_control'], {'type': 'ephemeral'})
            self.assertEqual(body['temperature'], 0)
            self.assertEqual([p.label for p in predictions], ['top_up_failed'] * 3)
            self.assertEqual(predictions[0].usage['cache_read_tokens'], 400)

    def test_failed_call_is_reported_not_hidden(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = make_task(tmp)
            contestant = AnthropicContestant(task, api_key='k', model='m')
            with mock.patch.object(contestant, '_post', side_effect=RuntimeError('HTTP 400')):
                prediction = contestant.predict(task.test_items()[:1])[0]
            self.assertIsNone(prediction.label)
            self.assertIn('HTTP 400', prediction.error)


class ClaudeCliContestantTests(unittest.TestCase):
    def _done(self, returncode=0, payload=None, stderr=''):
        return mock.Mock(returncode=returncode, stdout=json.dumps(payload) if payload is not None else '', stderr=stderr)

    def test_runs_claude_print_without_tools_and_keeps_reported_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = make_task(tmp)
            contestant = ClaudeCliContestant(task, model='opus', executable='claude', concurrency=1)
            payload = {'result': 'card_arrival', 'is_error': False, 'total_cost_usd': 0.002,
                       'usage': {'input_tokens': 5, 'output_tokens': 4, 'cache_read_input_tokens': 900}}
            with mock.patch('modelanvil.head_to_head.contestants.subprocess.run', return_value=self._done(payload=payload)) as run:
                predictions = contestant.predict(task.test_items())
            command = run.call_args.args[0]
            self.assertEqual(command[1], '-p')
            self.assertEqual(command[command.index('--tools') + 1], '')
            self.assertIn('--system-prompt', command)
            self.assertEqual(command[command.index('--model') + 1], 'opus')
            self.assertIn('Message: ', run.call_args.kwargs['input'])
            self.assertEqual([p.label for p in predictions], ['card_arrival'] * 3)
            result = score(predictions, task.answer_key(), task.labels)
            self.assertEqual(result['cost_usd_per_1000'], 2.0)

    def test_errors_are_retried_then_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = make_task(tmp)
            contestant = ClaudeCliContestant(task, model='opus', executable='claude')
            failed = self._done(returncode=1, payload={'is_error': True, 'result': 'Not logged in'})
            with mock.patch('modelanvil.head_to_head.contestants.subprocess.run', return_value=failed) as run, \
                    mock.patch('modelanvil.head_to_head.contestants.time.sleep'):
                prediction = contestant.predict(task.test_items()[:1])[0]
            self.assertEqual(run.call_count, 3)
            self.assertIsNone(prediction.label)
            self.assertIn('Not logged in', prediction.error)


try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, 'needs torch')
class SpecialistTests(unittest.TestCase):
    def test_trains_saves_and_reloads(self):
        from modelanvil.head_to_head.specialist import Specialist, SpecialistConfig, train_specialist
        with tempfile.TemporaryDirectory() as tmp:
            task = make_task(tmp)
            config = SpecialistConfig(buckets=1 << 12, dim=16, max_epochs=15, lr=0.05)
            model = train_specialist(task, config, log=lambda *a: None)
            self.assertGreaterEqual(model.accuracy([e for e in task.train_examples()]), 0.9)
            saved = model.save(Path(tmp) / 'model')
            again = Specialist.load(Path(tmp) / 'model')
            self.assertEqual(again.predict_one('someone stole my card 4'), model.predict_one('someone stole my card 4'))
            self.assertEqual(len(saved['sha256']), 64)
            self.assertIn('selected_epochs', json.loads((Path(tmp) / 'model' / 'specialist.json').read_text())['history'][-1])
