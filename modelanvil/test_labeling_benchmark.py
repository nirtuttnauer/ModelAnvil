"""The labeling benchmark is reproducible and never invents human timings (#291)."""
import json
import tempfile
from pathlib import Path

from django.test import SimpleTestCase

from modelanvil import labeling_benchmark as benchmark


class DatasetTests(SimpleTestCase):
    def test_fixed_dataset_is_deterministic_offline_and_complete(self):
        first, second = benchmark.dataset(), benchmark.dataset()
        self.assertEqual(first, second)
        self.assertEqual(len(first['rows']['classification']), 500)
        self.assertEqual(len(first['rows']['preference']), 200)
        self.assertFalse(first['network_required'])
        self.assertIn('authored:', first['provenance'])
        self.assertEqual(len(first['sha256']), 64)

    def test_written_jsonl_matches_the_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = benchmark.write_dataset(tmp)
            manifest = json.loads(paths['manifest'].read_text())
            self.assertEqual(manifest['sha256'], benchmark.dataset()['sha256'])
            rows = [json.loads(line) for line in paths['classification'].read_text().splitlines()]
            self.assertEqual(len(rows), 500)
            self.assertEqual(len({row['id'] for row in rows}), 500)


class MetricTests(SimpleTestCase):
    def test_rates_and_agreement_handle_empty_and_zero_duration(self):
        self.assertIsNone(benchmark.labels_per_hour(0, 10))
        self.assertIsNone(benchmark.labels_per_hour(10, 0))
        self.assertEqual(benchmark.labels_per_hour(100, 3600), 100.0)
        self.assertIsNone(benchmark.agreement([], 'label', 'gold_label'))
        self.assertEqual(benchmark.agreement([{'label': 'a', 'gold_label': 'a'},
                                              {'label': 'b', 'gold_label': 'a'}], 'label', 'gold_label'), 0.5)

    def test_edit_distance_and_correction_effort(self):
        self.assertEqual(benchmark.levenshtein('kitten', 'sitting'), 3)
        self.assertEqual(benchmark.levenshtein('', 'abc'), 3)
        effort = benchmark.correction_effort([
            {'prediction': 'positive', 'label': 'positive'},
            {'prediction': 'negative', 'label': 'neutral'},
        ], 'prediction', 'label')
        self.assertEqual(effort['accepted_without_edit_rate'], 0.5)
        self.assertEqual(effort['corrected_count'], 1)
        self.assertEqual(effort['mean_edit_distance_on_corrections'], 5.0)

    def test_summary_and_report_require_recorded_sessions(self):
        with self.assertRaisesRegex(ValueError, 'missing tool'):
            benchmark.summarize({'rows': []})
        run = {
            'tool': 'ModelAnvil', 'version': '0.2.1', 'started_at_seconds': 120,
            'first_label_seconds': 30, 'review_seconds': 600, 'labels': 20,
            'export_steps': 2,
            'rows': [{'prediction': 'positive', 'label': 'positive', 'gold_label': 'positive'}],
            'friction_fixes': ['Make the next sample button reachable from the keyboard.'],
        }
        summary = benchmark.summarize(run)
        self.assertEqual(summary['time_to_first_label_seconds'], 150)
        self.assertEqual(summary['labels_per_hour'], 120.0)
        self.assertEqual(summary['agreement_with_gold'], 1.0)
        result = benchmark.report([run])
        self.assertEqual(result['across_tools']['labels_per_hour']['median'], 120.0)
        self.assertEqual(len(result['friction_fixes']), 1)
        self.assertIn('never estimates', result['note'])
