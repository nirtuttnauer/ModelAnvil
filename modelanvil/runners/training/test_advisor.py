from django.test import SimpleTestCase

from modelanvil.runners.training import advisor

GIB = 1024 ** 3


class AdvisorTests(SimpleTestCase):
    def test_small_model_with_enough_data_gets_full_fine_tune(self):
        result = advisor.recommend(parameters=135_000_000, backend='cuda', memory_bytes=24 * GIB,
                                   examples=5_000, mean_tokens=180, p95_tokens=400)
        plan = result['plan']
        self.assertEqual(plan['method'], 'full')
        self.assertIsNone(plan['lora'])
        self.assertEqual(plan['precision'], 'bf16')
        self.assertEqual(plan['learning_rate'], 5e-5)
        self.assertEqual(plan['sequence_length'], 512)
        self.assertEqual(plan['effective_batch_size'], 16)
        self.assertEqual(plan['micro_batch_size'] * plan['gradient_accumulation_steps'], 16)
        self.assertEqual(result['memory']['fit']['status'], 'fits')
        self.assertIn('method', result['reasons'])

    def test_tiny_dataset_prefers_small_rank_lora_and_warns(self):
        result = advisor.recommend(parameters=360_000_000, backend='mps', memory_bytes=16 * GIB,
                                   examples=40, mean_tokens=60, p95_tokens=90)
        plan = result['plan']
        self.assertEqual(plan['method'], 'lora')
        self.assertEqual(plan['lora']['r'], 8)
        self.assertEqual(plan['lora']['alpha'], 16)
        self.assertEqual(plan['lora']['dropout'], 0.05)
        self.assertEqual(plan['epochs'], 5)
        self.assertEqual(plan['precision'], 'fp16')
        self.assertTrue(any('50 examples' in warning for warning in result['warnings']))

    def test_large_model_on_small_gpu_falls_back_to_qlora(self):
        result = advisor.recommend(parameters=7_000_000_000, backend='cuda', memory_bytes=12 * GIB,
                                   examples=2_000, mean_tokens=300, p95_tokens=700)
        self.assertEqual(result['plan']['method'], 'qlora')
        self.assertEqual(result['plan']['precision'], 'nf4')
        self.assertEqual(result['plan']['optimizer'], 'adamw_8bit')
        self.assertNotEqual(result['memory']['fit']['status'], 'too_large')

    def test_apple_silicon_uses_mlx_qlora_and_cpu_never_does(self):
        apple = advisor.recommend(parameters=3_000_000_000, backend='mps', memory_bytes=8 * GIB, examples=2_000)
        self.assertEqual(apple['plan']['method'], 'qlora')
        self.assertEqual(apple['plan']['optimizer'], 'adamw')
        cpu = advisor.recommend(parameters=7_000_000_000, backend='cpu', memory_bytes=8 * GIB, examples=2_000)
        self.assertEqual(cpu['plan']['method'], 'lora')
        self.assertEqual(cpu['memory']['fit']['status'], 'too_large')
        self.assertTrue(any('smaller model' in warning for warning in cpu['warnings']))

    def test_memory_drives_micro_batch_and_checkpointing(self):
        roomy = advisor.recommend(parameters=135_000_000, backend='cuda', memory_bytes=80 * GIB, examples=5_000, p95_tokens=400, mean_tokens=200)
        tight = advisor.recommend(parameters=1_700_000_000, backend='cuda', memory_bytes=8 * GIB, examples=5_000, p95_tokens=1000, mean_tokens=600)
        self.assertGreater(roomy['plan']['micro_batch_size'], tight['plan']['micro_batch_size'])
        self.assertFalse(roomy['plan']['gradient_checkpointing'])
        self.assertTrue(tight['plan']['gradient_checkpointing'])

    def test_lora_learning_rate_is_higher_than_full(self):
        full = advisor.recommend(parameters=135_000_000, backend='cuda', memory_bytes=24 * GIB, examples=5_000)
        lora = advisor.recommend(parameters=135_000_000, backend='cuda', memory_bytes=24 * GIB, examples=300)
        self.assertGreater(lora['plan']['learning_rate'], full['plan']['learning_rate'] * 3)
        self.assertEqual(lora['sweep']['learning_rate'], [1e-4, 2e-4, 4e-4])

    def test_goal_changes_rank_targets_and_epochs(self):
        fast = advisor.recommend(parameters=1_700_000_000, backend='cuda', memory_bytes=24 * GIB, examples=3_000, goal='fast')
        quality = advisor.recommend(parameters=1_700_000_000, backend='cuda', memory_bytes=24 * GIB, examples=3_000, goal='quality')
        self.assertEqual(fast['plan']['lora']['target_modules'], advisor.ATTENTION_ONLY)
        self.assertEqual(quality['plan']['lora']['target_modules'], advisor.ALL_LINEAR)
        self.assertLess(fast['plan']['lora']['r'], quality['plan']['lora']['r'])
        self.assertLess(fast['plan']['epochs'], quality['plan']['epochs'])

    def test_steps_and_packing(self):
        result = advisor.recommend(parameters=135_000_000, backend='cuda', memory_bytes=24 * GIB, examples=1_000, mean_tokens=40, p95_tokens=300)
        plan = result['plan']
        self.assertTrue(plan['packing'])
        # 1000 rows x 3 epochs, packed 40/512 per row, batch 16.
        self.assertEqual(plan['steps'], 15)
        self.assertGreaterEqual(plan['warmup_steps'], 5)

    def test_classification_caps_sequence_length_and_skips_packing(self):
        result = advisor.recommend(parameters=135_000_000, backend='cuda', memory_bytes=24 * GIB, examples=1_000,
                                   mean_tokens=40, p95_tokens=3000, task='classification')
        self.assertEqual(result['plan']['sequence_length'], 512)
        self.assertFalse(result['plan']['packing'])

    def test_unknown_memory_still_returns_a_plan(self):
        result = advisor.recommend(parameters=135_000_000, backend='cpu', examples=500)
        self.assertIsNone(result['memory']['fit'])
        self.assertEqual(result['plan']['precision'], 'fp32')
        self.assertEqual(len(result['minutes']), 2)
        self.assertLessEqual(result['minutes'][0], result['minutes'][1])

    def test_inferred_shape_is_plausible(self):
        shape = advisor.model_shape(135_000_000)
        self.assertTrue(400 <= shape.hidden <= 800)
        self.assertEqual(advisor.model_shape(10**9, layers=24, hidden=2048), advisor.Shape(24, 2048))

    def test_dataset_profile(self):
        profile = advisor.dataset_profile(['a' * 40] * 19 + ['b' * 400])
        self.assertEqual(profile['examples'], 20)
        self.assertEqual(profile['p95_tokens'], 10)
        self.assertEqual(profile['max_tokens'], 100)
        self.assertEqual(advisor.dataset_profile([])['examples'], 0)

    def test_rejects_bad_inputs(self):
        for kwargs in ({'parameters': 10}, {'parameters': 10**8, 'backend': 'tpu'}, {'parameters': 10**8, 'goal': 'max'},
                       {'parameters': 10**8, 'examples': -1}, {'parameters': 10**8, 'memory_bytes': 0}, {'parameters': 1.5e8}):
            with self.assertRaises(ValueError):
                advisor.recommend(**kwargs)
