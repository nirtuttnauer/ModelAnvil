from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase

from modelanvil.runners.training import early_stopping as stopping, hf_runtime, registry


class SpecTests(SimpleTestCase):
    def test_defaults_and_limits(self):
        self.assertIsNone(stopping.validate_spec(None))
        self.assertEqual(stopping.validate_spec({}), None)
        self.assertEqual(stopping.validate_spec({'patience': 3}), {'evaluations': 8, 'patience': 3, 'min_delta': 0.0, 'policy': stopping.POLICY})
        for bad, message in [({'evaluations': 2}, 'evaluations'), ({'evaluations': 13}, 'evaluations'), ({'patience': 0}, 'patience'),
                             ({'patience': 1.5}, 'patience'), ({'min_delta': -0.1}, 'min delta'), ({'min_delta': True}, 'min delta'),
                             ({'evaluations': 3, 'patience': 3}, 'smaller'), ({'surprise': 1}, 'Unsupported'), ('x', 'object')]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, message):
                stopping.validate_spec(bad)

    def test_interval_spreads_evaluations_and_ends_on_the_last_step(self):
        self.assertEqual(stopping.checkpoint_interval(1500, 8), 188)
        self.assertEqual(stopping.checkpoint_interval(8, 8), 1)
        self.assertEqual(stopping.checkpoint_interval(10, 3), 4)


class DecisionTests(SimpleTestCase):
    def test_patience_and_min_delta(self):
        self.assertEqual(stopping.decide([3.0, 2.5, 2.2], patience=2)['stop'], False)
        verdict = stopping.decide([3.0, 2.5, 2.6, 2.55], patience=2)
        self.assertEqual((verdict['stop'], verdict['best_index'], verdict['stale']), (True, 1, 2))
        self.assertTrue(stopping.decide([3.0, 2.99, 2.98], patience=2, min_delta=0.05)['stop'])
        self.assertFalse(stopping.decide([3.0, 2.5, 2.6, 2.4], patience=2)['stop'])
        with self.assertRaisesRegex(ValueError, 'finite'):
            stopping.decide([3.0, None], patience=1)

    def test_stop_record_skips_the_final_checkpoint_and_names_the_best(self):
        spec = stopping.validate_spec({'evaluations': 6, 'patience': 2})
        self.assertIsNone(stopping.stop_record([(100, 3.0), (200, 2.0)], spec, 600))
        record = stopping.stop_record([(100, 3.0), (200, 2.0), (300, 2.1), (400, 2.2)], spec, 600)
        self.assertEqual((record['stopped_at_step'], record['best_step'], record['steps_saved']), (400, 200, 200))
        self.assertIsNone(stopping.stop_record([(100, 3.0), (200, 2.0), (300, 2.1), (600, 2.2)], spec, 600))
        self.assertIsNone(stopping.stop_record([(100, 3.0)], None, 600))

    def test_stopped_early_only_at_the_recorded_step(self):
        run = SimpleNamespace(current_step=400, total_steps=600, hardware_config={'early_stop': {'stopped_at_step': 400}})
        self.assertTrue(stopping.stopped_early(run))
        self.assertFalse(stopping.stopped_early(SimpleNamespace(**{**run.__dict__, 'current_step': 300})))
        self.assertFalse(stopping.stopped_early(SimpleNamespace(current_step=400, total_steps=600, hardware_config={})))


class RegistryTests(SimpleTestCase):
    def test_gpu_profile_accepts_only_early_stopping(self):
        base = SimpleNamespace(architecture_ref=hf_runtime.RUNTIME_ID)
        with patch.object(hf_runtime, 'resolve_inputs', return_value='ok') as resolved:
            registry.resolve_inputs(base=base, hyperparameters={'early_stopping': {'patience': 2}})
            self.assertEqual(resolved.call_args.kwargs['early_stopping'], {'patience': 2})
            registry.resolve_inputs(base=base, hyperparameters={})
            self.assertNotIn('early_stopping', resolved.call_args.kwargs)
        for bad in ({'learning_rate': 1e-4}, {'early_stopping': {}, 'optimization': {}}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'does not expose custom'):
                registry.resolve_inputs(base=base, hyperparameters=bad)

    def test_gpu_profile_passes_early_stopping_and_distillation_side_by_side(self):
        base = SimpleNamespace(architecture_ref=hf_runtime.RUNTIME_ID)
        teacher = {'teacher_model_version': '00000000-0000-0000-0000-000000000001', 'temperature': 2, 'alpha': 0.5}
        with patch('modelanvil.runners.training.registry.split_hyperparameters',
                   side_effect=lambda h: (h.get('distillation'), {k: v for k, v in h.items() if k != 'distillation'})), \
                patch.object(hf_runtime, 'resolve_inputs', return_value='ok') as resolved:
            registry.resolve_inputs(base=base, hyperparameters={'early_stopping': {'patience': 2}, 'distillation': teacher})
        self.assertEqual(resolved.call_args.kwargs['early_stopping'], {'patience': 2})
        self.assertEqual(resolved.call_args.kwargs['distillation'], teacher)
