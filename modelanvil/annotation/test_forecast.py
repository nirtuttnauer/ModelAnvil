"""Label forecast: how many more reviewed labels a campaign needs for its accuracy goal."""
import unittest
from types import SimpleNamespace

from modelanvil.annotation.forecast import campaign_forecast, forecast


def snapshots(points):
    return [SimpleNamespace(cycle_no=index + 1, item_count=labels, qualification={'accuracy': accuracy})
            for index, (labels, accuracy) in enumerate(points)]


def curve(*labels):
    """Accuracy that follows error = 0.9 * labels ** -0.3 exactly."""
    return [(n, 1 - 0.9 * n ** -0.3) for n in labels]


class ForecastTests(unittest.TestCase):
    def test_power_law_curve_gives_the_labels_it_was_built_from(self):
        result = forecast(snapshots(curve(50, 100, 200)), 0.9)
        self.assertEqual(result['state'], 'forecast')
        # 0.1 = 0.9 * n ** -0.3  ->  n = 9 ** (1 / 0.3), about 1,500.
        self.assertEqual(result['labels_needed'], 1600)
        self.assertEqual(result['more_labels'], 1400)
        self.assertEqual(result['range'], [1600, 1600])
        self.assertIn('About 1400 more reviewed labels should reach the 90% goal', result['message'])

    def test_noisy_cycles_widen_the_range(self):
        points = [(50, 0.60), (100, 0.70), (200, 0.74), (400, 0.82)]
        result = forecast(snapshots(points), 0.88)
        self.assertEqual(result['state'], 'forecast')
        low, high = result['range']
        self.assertLess(low, high)
        self.assertLessEqual(low, result['labels_needed'])
        self.assertGreaterEqual(high, result['labels_needed'])
        self.assertGreater(low, 400)
        self.assertIn(f'likely {low - 400} to {high - 400}', result['message'])

    def test_goal_already_reached(self):
        result = forecast(snapshots(curve(50, 100)), 0.7)
        self.assertEqual(result['state'], 'reached')

    def test_needs_three_cycles_with_different_label_counts(self):
        result = forecast(snapshots([(50, 0.5), (100, 0.6)]), 0.8)
        self.assertEqual(result['state'], 'needs_cycles')
        self.assertIn('Close 1 more scored cycle', result['message'])
        repeated = forecast(snapshots([(50, 0.5), (50, 0.55), (100, 0.6)]), 0.8)
        self.assertEqual(repeated['state'], 'needs_cycles')

    def test_skips_cycles_without_a_finite_accuracy(self):
        points = snapshots(curve(50, 100, 200))
        points.insert(1, SimpleNamespace(cycle_no=9, item_count=150, qualification={'decision': 'rejected'}))
        points.append(SimpleNamespace(cycle_no=10, item_count=300, qualification={'accuracy': float('nan')}))
        points.append(SimpleNamespace(cycle_no=11, item_count=300, qualification={'accuracy': True}))
        result = forecast(points, 0.9)
        self.assertEqual(result['cycles_used'], [1, 2, 3])
        self.assertEqual(result['state'], 'forecast')

    def test_flat_or_falling_accuracy_is_not_forecast(self):
        result = forecast(snapshots([(50, 0.6), (100, 0.55), (200, 0.58)]), 0.8)
        self.assertEqual(result['state'], 'not_improving')
        self.assertNotIn('labels_needed', result)

    def test_refuses_to_extrapolate_far(self):
        result = forecast(snapshots(curve(50, 100, 200)), 0.95)
        self.assertEqual(result['state'], 'out_of_reach')
        self.assertIn('more than 20 times the 200 labels', result['message'])

    def test_one_odd_cycle_makes_it_unsteady(self):
        result = forecast(snapshots([(50, 0.50), (100, 0.70), (200, 0.65), (400, 0.68)]), 0.9)
        self.assertIn(result['state'], ('unsteady', 'out_of_reach'))
        self.assertNotIn('labels_needed', result)

    def test_perfect_accuracy_does_not_break_the_fit(self):
        result = forecast(snapshots([(50, 0.5), (100, 0.8), (200, 1.0)]), 0.99)
        self.assertEqual(result['state'], 'reached')


class CampaignForecastTests(unittest.TestCase):
    def campaign(self, configuration, points=()):
        return SimpleNamespace(configuration=configuration,
                               snapshots=SimpleNamespace(all=lambda: snapshots(points)))

    def test_campaign_without_scored_cycles_has_none(self):
        self.assertIsNone(campaign_forecast(self.campaign({})))
        self.assertIsNone(campaign_forecast(self.campaign({'cycle': {'min_accuracy': 1}})))

    def test_uses_the_campaign_goal(self):
        result = campaign_forecast(self.campaign({'cycle': {'min_accuracy': 0.9}}, curve(50, 100, 200)))
        self.assertEqual(result['target_accuracy'], 0.9)
        self.assertEqual(result['state'], 'forecast')
        default = campaign_forecast(self.campaign({'cycle': {}}, curve(50, 100, 200)))
        self.assertEqual(default['target_accuracy'], 0.7)


if __name__ == '__main__':
    unittest.main()
