import hashlib
import uuid

from django.test import SimpleTestCase

from contracts import validate_envelope
from modelanvil.data import mixing


def envelope(text, group=None, role=None):
    sample = str(uuid.uuid4())
    return {'schema_version': '1.0', 'sample_id': sample, 'source_group_id': group or sample,
            'blocks': [{'block_id': 'b', 'type': 'text', 'text': text, **({'role': role} if role else {})}],
            'provenance': {'source_snapshot_ref': 'snap', 'source_record_key': sample, 'content_sha256': hashlib.sha256(text.encode()).hexdigest()}}


def manifest(texts, held=()):
    rows = [envelope(text) for text in texts]
    held_rows = [envelope(text) for text in held]
    return {'rows': rows + held_rows, 'split_manifest': {'train': [r['sample_id'] for r in rows],
            'validation': [r['sample_id'] for r in held_rows[:1]], 'test': [r['sample_id'] for r in held_rows[1:]]}}


def component(label, prepared, weight=1):
    return {'label': label, 'name': label, 'weight': weight, 'prepared': prepared}


class MixingTests(SimpleTestCase):
    def test_weights_set_training_shares_and_held_out_rows_stay_held_out(self):
        task = manifest([f'task {i}' for i in range(60)], held=['task held v', 'task held t'])
        general = manifest([f'general {i}' for i in range(200)], held=['general held'])
        prepared, report = mixing.build_mixture([component('task', task, 3), component('general', general, 1)], total_train=80)
        self.assertEqual(report['train_rows'], 80)
        self.assertEqual([s['used'] for s in report['sources']], [60, 20])
        self.assertEqual(report['shares'], {'task': 0.75, 'general': 0.25})
        self.assertEqual(report['validation_rows'], 2)
        self.assertEqual(report['test_rows'], 1)
        held_texts = {mixing.row_text(r) for r in prepared['rows'] if r['sample_id'] not in prepared['split_manifest']['train']}
        self.assertEqual(held_texts, {'task held v', 'task held t', 'general held'})
        for row in prepared['rows']:
            validate_envelope(row)
        train_groups = {r['source_group_id'] for r in prepared['rows'] if r['sample_id'] in prepared['split_manifest']['train']}
        held_groups = {r['source_group_id'] for r in prepared['rows'] if r['sample_id'] not in prepared['split_manifest']['train']}
        self.assertFalse(train_groups & held_groups)

    def test_small_sources_repeat_up_to_the_cap_with_new_ids(self):
        small = manifest([f'rare {i}' for i in range(10)])
        big = manifest([f'common {i}' for i in range(100)])
        prepared, report = mixing.build_mixture([component('small', small, 1), component('big', big, 1)], total_train=60, max_repeat=2)
        small_report = report['sources'][0]
        self.assertEqual((small_report['requested'], small_report['used'], small_report['repeated'], small_report['shortfall']), (30, 20, 10, 10))
        ids = [r['sample_id'] for r in prepared['rows']]
        self.assertEqual(len(ids), len(set(ids)))
        repeats = [r for r in prepared['rows'] if r['metadata']['mixture']['repeat']]
        self.assertEqual(len(repeats), 10)

    def test_duplicates_and_held_out_overlap_are_removed(self):
        a = manifest(['same text', 'only a', 'leaks into test'])
        b = manifest(['same text', 'only b'], held=['leaks into test', 'b test'])
        prepared, report = mixing.build_mixture([component('a', a), component('b', b)])
        self.assertEqual(report['duplicates_removed'], 1)
        self.assertEqual(report['held_out_overlap_removed'], 1)
        train = [mixing.row_text(r) for r in prepared['rows'] if r['sample_id'] in prepared['split_manifest']['train']]
        self.assertNotIn('leaks into test', train)
        self.assertEqual(train.count('same text'), 1)

    def test_curriculum_orders(self):
        a = manifest(['a' * n for n in (50, 5, 30)])
        b = manifest(['b' * n for n in (40, 10, 20)])
        prepared, _ = mixing.build_mixture([component('a', a), component('b', b)], curriculum='short_to_long')
        train = [mixing.row_text(r) for r in prepared['rows'] if r['sample_id'] in prepared['split_manifest']['train']]
        self.assertEqual([len(t) for t in train], sorted(len(t) for t in train))
        prepared, _ = mixing.build_mixture([component('a', a), component('b', b)], curriculum='staged')
        order = [r['metadata']['mixture']['source'] for r in prepared['rows'] if r['sample_id'] in prepared['split_manifest']['train']]
        self.assertEqual(order, ['a'] * 3 + ['b'] * 3)

    def test_deterministic_for_a_seed(self):
        a, b = manifest([f'a{i}' for i in range(30)]), manifest([f'b{i}' for i in range(30)])
        first, _ = mixing.build_mixture([component('a', a), component('b', b)], total_train=20, seed='7')
        again, _ = mixing.build_mixture([component('a', a), component('b', b)], total_train=20, seed='7')
        other, _ = mixing.build_mixture([component('a', a), component('b', b)], total_train=20, seed='8')
        self.assertEqual(first['rows'], again['rows'])
        self.assertEqual(first['recipe_digest'], again['recipe_digest'])
        self.assertNotEqual(first['recipe_digest'], other['recipe_digest'])

    def test_quotas_sum_exactly(self):
        quotas = mixing.plan_quotas([{'label': x, 'weight': 1} for x in 'abc'], {'a': 50, 'b': 50, 'c': 50}, 100)
        self.assertEqual(sum(quotas.values()), 100)

    def test_rejects_bad_requests(self):
        a = manifest(['x'])
        for kwargs in ({'total_train': 0}, {'curriculum': 'random'}, {'max_repeat': 9}):
            with self.assertRaises(ValueError):
                mixing.build_mixture([component('a', a), component('b', manifest(['y']))], **kwargs)
        with self.assertRaises(ValueError):
            mixing.build_mixture([component('a', a)])
        with self.assertRaises(ValueError):
            mixing.build_mixture([component('a', a), component('a', a)])
        with self.assertRaises(ValueError):
            mixing.build_mixture([component('a', a, 0), component('b', manifest(['y']))])
