"""The one rule for better, worse and can't tell: its boundaries, and how often it calls equal models better."""
import random
from collections import Counter

from django.test import SimpleTestCase

from modelanvil.core.decision_report import BETTER, NO_CLEAR_DIFFERENCE, TOO_FEW_CASES, WORSE, build_report, judge, judge_counts, mcnemar
from modelanvil.head_to_head import scoring

COMPARISONS = 10_000


class VerdictRuleTests(SimpleTestCase):
    def test_six_wins_are_better_and_five_are_not(self):
        self.assertEqual(judge_counts(6, 0, 30)['outcome'], BETTER)
        self.assertEqual(judge_counts(5, 0, 30)['outcome'], NO_CLEAR_DIFFERENCE)
        self.assertEqual(judge_counts(0, 6, 30)['outcome'], WORSE)
        self.assertEqual(judge_counts(0, 5, 30)['outcome'], NO_CLEAR_DIFFERENCE)

    def test_29_cases_are_always_too_few(self):
        for wins in range(30):
            for losses in range(30 - wins):
                self.assertEqual(judge_counts(wins, losses, 29)['outcome'], TOO_FEW_CASES)

    def test_no_disagreements_is_no_clear_difference(self):
        self.assertEqual(judge([True] * 30, [True] * 30), {'outcome': NO_CLEAR_DIFFERENCE, 'cases': 30, 'wins': 0, 'losses': 0, 'p_value': 1.0})
        self.assertEqual(judge([], [])['outcome'], TOO_FEW_CASES)

    def test_answers_must_be_paired(self):
        with self.assertRaises(ValueError):
            judge([True] * 30, [True] * 29)

    def test_head_to_head_uses_the_same_test(self):
        self.assertIs(scoring.mcnemar, mcnemar)
        self.assertEqual(mcnemar([True, True, False], [False, True, True]), {'only_a': 1, 'only_b': 1, 'p_value': 1.0})

    def test_a_slice_that_got_worse_stops_an_accept(self):
        def rows(passed):
            return [{'case_id': str(i), 'passed': p, 'slice_name': 'a' if i < 40 else 'b'} for i, p in enumerate(passed)]
        report = build_report(candidate_rows=rows([True] * 40 + [False] * 6 + [True] * 24), baseline_rows=rows([False] * 40 + [True] * 30),
                              evidence_level='integrated_execution', status='completed')
        self.assertEqual((report['outcome'], report['recommended_outcome']), (BETTER, 'inconclusive'))
        self.assertIn('got worse: b', report['gate']['reason'])


class FalseWinTests(SimpleTestCase):
    def test_equal_models_are_rarely_called_better(self):
        """Two equally good models with independent answers, compared 10,000 times at each accuracy and test size."""
        rng = random.Random(20261227)
        for cases in (30, 60, 100, 300):
            for accuracy in (0.5, 0.7, 0.9, 0.97):
                one_sided = 2 * accuracy * (1 - accuracy)  # the chance that exactly one of the two is right
                better = 0
                for (wins, losses), times in Counter(self.draw(rng, cases, one_sided) for _ in range(COMPARISONS)).items():
                    better += times * (judge_counts(wins, losses, cases)['outcome'] == BETTER)
                with self.subTest(cases=cases, accuracy=accuracy):
                    self.assertLessEqual(better / COMPARISONS, 0.05)

    @staticmethod
    def draw(rng, cases, one_sided):
        disagree = rng.binomialvariate(cases, one_sided)
        wins = rng.binomialvariate(disagree, 0.5)
        return wins, disagree - wins
