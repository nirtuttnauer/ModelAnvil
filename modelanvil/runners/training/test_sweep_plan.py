from django.test import SimpleTestCase

from modelanvil.runners.training.sweep_plan import SweepError, expand_grid, sweep_tag, trial_label, trial_payload


class SweepPlanTests(SimpleTestCase):
    def test_grid_is_every_combination_in_a_stable_order(self):
        grid = expand_grid({'initialization_seed': [1, 2], 'learning_rate': [1e-4, 3e-4]})
        self.assertEqual(grid, [
            {'learning_rate': 1e-4, 'initialization_seed': 1}, {'learning_rate': 1e-4, 'initialization_seed': 2},
            {'learning_rate': 3e-4, 'initialization_seed': 1}, {'learning_rate': 3e-4, 'initialization_seed': 2}])

    def test_grid_rejects_unsafe_or_pointless_sweeps(self):
        for vary, message in [({}, 'at least one'), ({'batch_size': [1, 2]}, 'only learning rate'),
                              ({'learning_rate': [1e-4]}, 'at least two'), ({'learning_rate': [0, 1e-4]}, 'above 0'),
                              ({'learning_rate': [1e-4, 1e-4]}, 'repeated'), ({'total_steps': [10, 2.5]}, 'whole numbers'),
                              ({'total_steps': [10, 5000]}, '3000'), ({'initialization_seed': [True, 2]}, 'numbers'),
                              ({'learning_rate': [1e-4, 2e-4, 3e-4], 'initialization_seed': [1, 2, 3]}, '9 trials'),
                              ({'learning_rate': '1e-4'}, 'at least one value')]:
            with self.subTest(vary=vary), self.assertRaisesMessage(SweepError, message):
                expand_grid(vary)

    def test_trial_payload_keeps_base_settings_and_merges_learning_rate(self):
        base = {'total_steps': 50, 'hyperparameters': {'validation_interval': 5}}
        payload = trial_payload(base, {'learning_rate': 2e-4, 'initialization_seed': 7})
        self.assertEqual(payload, {'total_steps': 50, 'initialization_seed': 7,
                                   'hyperparameters': {'validation_interval': 5, 'learning_rate': 2e-4}})
        self.assertEqual(base, {'total_steps': 50, 'hyperparameters': {'validation_interval': 5}})

    def test_labels_and_tags_name_only_the_varied_settings(self):
        values = {'learning_rate': 0.0002, 'total_steps': 300, 'initialization_seed': 7}
        self.assertEqual(trial_label(values), 'lr 0.0002 · 300 steps · seed 7')
        tag = sweep_tag('abc', 1, {'total_steps': 300}, 4)
        self.assertEqual(tag, {'id': 'abc', 'index': 1, 'size': 4, 'values': {'total_steps': 300}, 'varied': ['total_steps'], 'label': '300 steps'})
