"""The training run report's verdicts: each one fires on the history it describes, and only then."""
from django.test import SimpleTestCase

from modelanvil.runners.training.run_report import diagnose


def curve(values, start=0, every=10):
    return [(start + i * every, value) for i, value in enumerate(values)]


class DiagnoseTests(SimpleTestCase):
    def test_healthy_run_that_levelled_off(self):
        result = diagnose(curve([3.0, 2.2, 1.7, 1.45, 1.42, 1.41, 1.405, 1.402, 1.40]),
                          curve([2.9, 1.6, 1.5], every=40), baseline_validation=3.1)
        self.assertEqual(result['verdict'], 'healthy')
        self.assertEqual(result['best_step'], 80)
        self.assertAlmostEqual(result['validation_improvement'], (3.1 - 1.5) / 3.1)

    def test_still_improving_suggests_more_steps(self):
        result = diagnose(curve([4.0, 3.6, 3.2, 2.8, 2.4, 2.0]), curve([3.9, 3.0, 2.2], every=25))
        self.assertEqual(result['verdict'], 'still_improving')
        self.assertGreater(result['tail_improvement'], 0.03)

    def test_overfitting_points_at_the_best_checkpoint(self):
        result = diagnose(curve([3.0, 2.0, 1.4, 1.0, 0.7, 0.5]), curve([2.8, 1.9, 2.1, 2.4], every=20))
        self.assertEqual(result['verdict'], 'overfitting')
        self.assertEqual(result['best_step'], 20)
        self.assertAlmostEqual(result['overfit_rise'], (2.4 - 1.9) / 1.9)

    def test_barely_learned(self):
        result = diagnose(curve([2.0, 1.99, 1.98, 1.97, 1.97, 1.96]), [])
        self.assertEqual(result['verdict'], 'barely_learned')

    def test_rising_or_non_finite_loss_is_divergence(self):
        self.assertEqual(diagnose(curve([2.0, 2.3, 2.8, 3.5, 4.4, 6.0]), [])['verdict'], 'diverged')
        self.assertEqual(diagnose(curve([2.0, float('nan'), 1.0]), [])['verdict'], 'diverged')

    def test_running_and_failed_runs_are_not_judged(self):
        self.assertEqual(diagnose(curve([3.0, 2.0, 1.0]), [], status='running')['verdict'], 'in_progress')
        self.assertEqual(diagnose(curve([3.0, 2.0, 1.0]), [], status='failed')['verdict'], 'failed')

    def test_early_stop_record_wins(self):
        result = diagnose(curve([3.0, 2.0, 1.0, 0.8]), curve([2.0, 1.5, 1.6], every=10),
                          early_stop={'best_step': 10, 'best_validation_loss': 1.5})
        self.assertEqual(result['verdict'], 'stopped_early')
        self.assertEqual(result['best_step'], 10)

    def test_too_few_points_cannot_decide(self):
        result = diagnose(curve([3.0, 2.0]), [])
        self.assertEqual(result['verdict'], 'not_enough_data')
        self.assertIsNone(result['best_validation_loss'])
