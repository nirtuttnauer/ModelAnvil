from django.test import SimpleTestCase

from modelanvil.runners import task_metrics as tm
from modelanvil.runners.eval_executor import default_eval_scorer, validate_local_suite
from modelanvil.runners.guided_comparison import resolve_scorer


def cases(*answers):
    return [{'case_id': f'c{i}', 'input_prompt': 'q', 'expected_output': answer} for i, answer in enumerate(answers)]


class ScorerTests(SimpleTestCase):
    def test_token_f1_ignores_case_punctuation_and_articles(self):
        self.assertEqual(tm.token_f1('The answer is Paris.', 'paris is the answer'), 1.0)
        self.assertAlmostEqual(tm.token_f1('reset your password in settings', 'open settings to reset the password'), 0.6, places=2)
        self.assertEqual(tm.token_f1('', 'x'), 0.0)

    def test_json_match_counts_fields_and_tolerates_fences_and_order(self):
        expected = '{"name": "Ada", "role": {"title": "Engineer", "level": 3}}'
        self.assertEqual(tm.json_match('```json\n{"role": {"level": 3, "title": "engineer"}, "name": "Ada"}\n```', expected), 1.0)
        self.assertAlmostEqual(tm.json_match('Here: {"name": "Ada", "role": {"title": "Engineer", "level": 2}}', expected), 2 / 3)
        self.assertEqual(tm.json_match('not json', expected), 0.0)

    def test_label_mapping(self):
        labels = ['Billing', 'Bug report', 'Other']
        self.assertEqual(tm.predicted_label('bug report', labels), 'Bug report')
        self.assertEqual(tm.predicted_label('Billing\nBecause the user mentions an invoice.', labels), 'Billing')
        self.assertEqual(tm.predicted_label('This looks like a billing question.', labels), 'Billing')
        self.assertIsNone(tm.predicted_label('Billing or other, hard to say', labels))
        self.assertIsNone(tm.predicted_label('', labels))

    def test_default_scorer_dispatches_task_scorers(self):
        self.assertEqual(default_eval_scorer('Safe.', 'safe', 'label', {'labels': ['safe', 'unsafe']}), (1.0, True))
        self.assertEqual(default_eval_scorer('unsafe', 'safe', 'label', {'labels': ['safe', 'unsafe']}), (0.0, False))
        self.assertEqual(default_eval_scorer('Order #A-123 shipped', '', 'regex', {'pattern': r'#A-\d+'}), (1.0, True))
        score, passed = default_eval_scorer('open settings then reset', 'reset it in settings', 'token_f1', {'threshold': 0.5})
        self.assertTrue(passed)
        self.assertGreaterEqual(score, 0.5)

    def test_validation_of_task_configs(self):
        validate_local_suite(cases('a', 'b'), 'label', {'labels': ['a', 'b']})
        for scorer, config in (('label', {'labels': ['a']}), ('label', {'labels': ['A', 'a']}), ('token_f1', {'threshold': 0}),
                               ('regex', {'pattern': '('}), ('regex', {}), ('bogus', {})):
            with self.assertRaises(ValueError):
                validate_local_suite(cases('a', 'b'), scorer, config)


class SuggestionTests(SimpleTestCase):
    def test_suggests_scorer_from_expected_answers(self):
        self.assertEqual(tm.suggest_scorer(cases('safe', 'unsafe', 'safe', 'unsafe', 'Safe'))['scorer_type'], 'label')
        self.assertEqual(tm.suggest_scorer(cases('safe', 'unsafe', 'safe', 'unsafe'))['scorer_config'], {'labels': ['safe', 'unsafe']})
        self.assertEqual(tm.suggest_scorer(cases('{"a": 1}', '{"a": 2}'))['scorer_type'], 'json_match')
        self.assertEqual(tm.suggest_scorer(cases('3', '4.5'))['scorer_type'], 'numeric_tolerance')
        self.assertEqual(tm.suggest_scorer(cases('Paris', 'Rome'))['scorer_type'], 'exact_match')
        long = 'Open Settings, choose Billing and press Download invoice to save a PDF copy.'
        self.assertEqual(tm.suggest_scorer(cases(long, long + ' Then email it.'))['scorer_type'], 'token_f1')
        self.assertEqual(tm.suggest_scorer([])['scorer_type'], 'exact_match')

    def test_resolve_scorer_auto_explicit_and_invalid(self):
        held = cases('yes', 'no', 'yes', 'no')
        self.assertEqual(resolve_scorer(held)['scorer_type'], 'label')
        self.assertEqual(resolve_scorer(held, 'exact_match'), {'scorer_type': 'exact_match', 'scorer_config': {}, 'reason': 'Chosen by you.'})
        self.assertEqual(resolve_scorer(cases('Yes', 'no', 'maybe'), 'label')['scorer_config'], {'labels': ['maybe', 'no', 'Yes']})
        self.assertEqual(resolve_scorer(held, {'scorer_type': 'regex', 'scorer_config': {'pattern': 'y'}})['scorer_type'], 'regex')
        with self.assertRaises(ValueError):
            resolve_scorer(held, {'scorer_type': 'regex'})
        with self.assertRaises(ValueError):
            resolve_scorer(held, 42)


class ReportTests(SimpleTestCase):
    def row(self, case_id, expected, candidate, baseline, labels=('safe', 'unsafe')):
        cand = default_eval_scorer(candidate, expected, 'label', {'labels': list(labels)})
        base = default_eval_scorer(baseline, expected, 'label', {'labels': list(labels)})
        return {'case_id': case_id, 'expected': expected, 'candidate': candidate, 'baseline': baseline,
                'candidate_score': cand[0], 'candidate_passed': cand[1], 'baseline_score': base[0], 'baseline_passed': base[1]}

    def test_classification_report_shows_balanced_accuracy_and_changes(self):
        # The base model always says "safe": 75% accuracy but only 50% balanced accuracy.
        rows = [self.row('1', 'safe', 'safe', 'safe'), self.row('2', 'safe', 'safe', 'safe'), self.row('3', 'safe', 'unsafe', 'safe'),
                self.row('4', 'unsafe', 'unsafe', 'safe')]
        report = tm.task_report(rows, 'label', {'labels': ['safe', 'unsafe']})
        self.assertEqual(report['headline'], 'balanced_accuracy')
        self.assertEqual(report['baseline']['pass_rate'], 0.75)
        self.assertEqual(report['baseline']['balanced_accuracy'], 0.5)
        self.assertEqual(report['candidate']['balanced_accuracy'], 0.8333)
        self.assertEqual(report['delta'], 0.3333)
        self.assertEqual(report['changes'], {'improved': 1, 'regressed': 1, 'unchanged': 2, 'improved_cases': ['4'], 'regressed_cases': ['3']})
        unsafe = next(item for item in report['candidate']['per_label'] if item['label'] == 'unsafe')
        self.assertEqual((unsafe['precision'], unsafe['recall'], unsafe['support']), (0.5, 1.0, 1))
        self.assertEqual(report['baseline']['confusion']['unsafe'], {'safe': 1, 'unsafe': 0, 'Other': 0})

    def test_free_text_report_without_baseline(self):
        rows = [{'case_id': 'a', 'expected': 'x y', 'candidate': 'x y', 'baseline': None, 'candidate_score': 1.0, 'candidate_passed': True,
                 'baseline_score': None, 'baseline_passed': None},
                {'case_id': 'b', 'expected': 'x y', 'candidate': 'x', 'baseline': None, 'candidate_score': 0.5, 'candidate_passed': False,
                 'baseline_score': None, 'baseline_passed': None}]
        report = tm.task_report(rows, 'token_f1', {})
        self.assertEqual(report['headline'], 'mean_score')
        self.assertEqual(report['candidate'], {'mean_score': 0.75, 'pass_rate': 0.5})
        self.assertIsNone(report['baseline'])
        self.assertIsNone(report['delta'])
