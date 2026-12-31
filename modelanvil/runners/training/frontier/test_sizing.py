"""Sizing any model from an SLM to a frontier MoE to a requested parameter count."""
from django.test import SimpleTestCase

from modelanvil.runners.training.frontier.planner import plan_training
from modelanvil.runners.training.frontier.sizing import MAX_TARGET, MIN_TARGET, size_model
from modelanvil.runners.training.frontier.spec import breakdown, resolve_model, spec_from_dict, training_config


class SizingTests(SimpleTestCase):
    def test_dense_models_span_slm_to_very_large_within_two_percent(self):
        for target in (10_000_000, 135_000_000, 500_000_000, 1_500_000_000, 7_000_000_000, 70_000_000_000, 405_000_000_000):
            with self.subTest(target=target):
                sized = size_model(target, kind="dense")
                spec = spec_from_dict(sized["spec"])
                counts = breakdown(spec)
                self.assertEqual(counts["total"], sized["actual_parameters"])
                self.assertEqual(counts["active"], sized["active_parameters"])
                self.assertLess(sized["relative_error"], 0.02)
                self.assertLess(abs(sized["actual_parameters"] - target) / target, 0.02)
                self.assertEqual(sized["spec"]["name"], spec.name)
                self.assertTrue(sized["spec"]["name"].startswith("sized-dense-"))
                self.assertEqual(sized["digest"], sized["digest"])
                self.assertEqual(training_config(spec)["parameter_count_total"], sized["actual_parameters"])
                self.assertEqual(sized["recommended_tokens"], 20 * sized["active_parameters"])
                self.assertTrue(64 <= spec.head_dim <= 256)
                self.assertEqual(spec.experts, 1)

    def test_large_dense_shapes_use_gqa_friendly_head_counts(self):
        spec = spec_from_dict(size_model(7_000_000_000)["spec"])
        self.assertEqual(spec.heads % 8, 0)
        self.assertEqual(spec.kv_heads, 8)
        self.assertGreaterEqual(spec.layers, 16)
        big = spec_from_dict(size_model(405_000_000_000)["spec"])
        self.assertEqual(big.heads % 8, 0)
        self.assertEqual(big.kv_heads, 8)

    def test_moe_models_hit_total_target_and_keep_active_share_small(self):
        for target in (30_000_000_000, 300_000_000_000, 1_000_000_000_000, 5_000_000_000_000):
            with self.subTest(target=target):
                sized = size_model(target, kind="moe")
                spec = spec_from_dict(sized["spec"])
                counts = breakdown(spec)
                self.assertLess(sized["relative_error"], 0.02)
                self.assertGreater(spec.experts, 1)
                self.assertLess(spec.active_experts, spec.experts)
                self.assertLess(sized["active_parameters"], sized["actual_parameters"] / 5)
                self.assertEqual(counts["routed_expert_parameters"] + counts["dense_total"], counts["total"])
                self.assertTrue(sized["spec"]["name"].startswith("sized-moe-"))
                self.assertEqual(spec.heads % 8, 0)

    def test_moe_controls_are_honoured(self):
        sized = size_model(300_000_000_000, kind="moe", experts=64, active_experts=4)
        spec = spec_from_dict(sized["spec"])
        self.assertEqual((spec.experts, spec.active_experts), (64, 4))
        self.assertLess(sized["relative_error"], 0.02)
        sparse = size_model(1_000_000_000_000, kind="moe", active_fraction=0.02)
        denser = size_model(1_000_000_000_000, kind="moe", active_fraction=0.12)
        self.assertLess(sparse["active_parameters"], denser["active_parameters"])
        self.assertLess(sparse["relative_error"], 0.02)
        self.assertLess(denser["relative_error"], 0.02)

    def test_sizing_is_deterministic_and_accepts_explicit_shape_options(self):
        first = size_model(2_000_000_000, vocab=65536, context=4096, tied=True, gated=False, head_dim=64)
        second = size_model(2_000_000_000, vocab=65536, context=4096, tied=True, gated=False, head_dim=64)
        self.assertEqual(first, second)
        self.assertEqual(first["spec"]["vocab"], 65536)
        self.assertEqual(first["spec"]["context"], 4096)
        self.assertTrue(first["spec"]["tied"])
        self.assertFalse(first["spec"]["gated"])
        self.assertEqual(first["spec"]["head_dim"], 64)
        self.assertLess(first["relative_error"], 0.02)

    def test_sizing_refuses_out_of_range_or_inconsistent_requests(self):
        cases = [
            (MIN_TARGET - 1, {}), (MAX_TARGET + 1, {}), (True, {}), (1.5e9, {}),
            (1_000_000_000, {"kind": "sparse"}), (1_000_000_000, {"kind": "dense", "experts": 8}),
            (1_000_000_000, {"kind": "moe", "head_dim": 96}), (1_000_000_000, {"kind": "moe", "vocab": 100}),
            (1_000_000_000, {"kind": "moe", "context": 100}), (1_000_000_000, {"kind": "moe", "tied": "yes"}),
            (1_000_000_000, {"kind": "moe", "experts": 4, "active_experts": 5}),
            (1_000_000_000, {"kind": "moe", "experts": 4, "active_experts": 2, "active_fraction": 0.1}),
            (1_000_000_000, {"kind": "moe", "active_fraction": 0.0}),
        ]
        for target, options in cases:
            with self.subTest(target=target, options=options):
                with self.assertRaises(ValueError):
                    size_model(target, **options)

    def test_any_size_resolves_into_the_planner(self):
        spec, defaults = resolve_model({"target_parameters": 7_000_000_000})
        self.assertEqual(defaults, {"sequence_length": 4096})
        self.assertEqual(spec.name, "sized-dense-7b")
        plan = plan_training({"target_parameters": 7_000_000_000}, {}, {"accelerator": "h100-sxm-80", "nodes": 1,
                                                                        "gpus_per_node": 8, "runtime": "kubernetes"})
        self.assertTrue(plan["feasible"])
        self.assertEqual(plan["training"]["tokens"], 20 * plan["model"]["breakdown"]["active"])
        self.assertLess(plan["model"]["breakdown"]["total"], 8_000_000_000)
        moe = plan_training({"target_parameters": 1_000_000_000_000, "kind": "moe"}, {},
                            {"accelerator": "h200-sxm-141", "nodes": 128, "gpus_per_node": 8, "runtime": "nebius"})
        self.assertTrue(moe["feasible"])
        self.assertGreater(moe["model"]["breakdown"]["total"], 9 * 10 ** 11)
        self.assertLess(moe["model"]["breakdown"]["active"], 10 ** 11)
        with self.assertRaises(ValueError):
            resolve_model({"target_parameters": 7_000_000_000, "nonsense": 1})


class PatternSizingTests(SimpleTestCase):
    def test_mla_moe_sizing_builds_a_deepseek_style_shape_near_the_target(self):
        sized = size_model(671_000_000_000, kind="moe", attention="mla", experts=256, active_experts=8,
                           first_dense_layers=3, shared_expert_ratio=0.5, mtp_modules=1)
        spec = spec_from_dict(sized["spec"])
        self.assertLess(sized["relative_error"], 0.02)
        self.assertEqual(spec.attention, "mla")
        self.assertEqual(spec.experts, 256)
        self.assertEqual(spec.active_experts, 8)
        self.assertEqual(spec.first_dense_layers, 3)
        self.assertGreater(spec.shared_intermediate, 0)
        self.assertEqual(spec.mtp_modules, 1)
        self.assertEqual(spec.kv_heads, 0)
        self.assertEqual(spec.head_dim, 0)
        self.assertTrue({"mla", "moe", "shared-experts", "multi-token-prediction"} <= set(sized["patterns"]))
        self.assertLess(sized["active_parameters"], sized["actual_parameters"] / 10)
        self.assertEqual(sized["breakdown"]["mtp_total"] > 0, True)
        self.assertEqual(sized["recommended_tokens"], 20 * sized["active_parameters"])
        self.assertEqual(sized["architecture_config"]["attention"], "mla")

    def test_linear_hybrid_and_interleaved_sizing_honour_pattern_options(self):
        linear = size_model(80_000_000_000, kind="moe", linear_attention_fraction=0.75, linear_kind="gated_deltanet")
        spec = spec_from_dict(linear["spec"])
        self.assertLess(linear["relative_error"], 0.02)
        self.assertEqual(spec.linear_kind, "gated_deltanet")
        self.assertEqual(spec.linear_attention_layers, round(spec.layers * 0.75))
        self.assertGreater(spec.layers - spec.linear_attention_layers, 0)
        self.assertIn("linear-attention-hybrid", linear["patterns"])
        local = size_model(109_000_000_000, kind="moe", moe_layer_frequency=2, local_attention_fraction=0.5,
                           sliding_window=8192, qk_norm=True, attention_sinks=True)
        local_spec = spec_from_dict(local["spec"])
        self.assertLess(local["relative_error"], 0.02)
        self.assertEqual(local_spec.moe_layer_frequency, 2)
        self.assertEqual(local_spec.local_attention_layers, round(local_spec.layers * 0.5))
        self.assertEqual(local_spec.sliding_window, 8192)
        self.assertTrue(local_spec.qk_norm and local_spec.attention_sinks)
        self.assertIn("interleaved-moe", local["patterns"])
        self.assertIn("sliding-window", local["patterns"])
        dense_local = size_model(500_000_000, kind="dense", local_attention_fraction=0.75, sliding_window=4096)
        self.assertLess(dense_local["relative_error"], 0.02)
        self.assertGreater(dense_local["spec"]["local_attention_layers"], 0)
        self.assertIn("sliding-window", dense_local["patterns"])

    def test_pattern_sizing_rejects_inconsistent_options(self):
        bad = [
            dict(target_parameters=1_000_000_000, attention="linear"),
            dict(target_parameters=1_000_000_000, attention="gqa", mla_kv_lora_rank=64),
            dict(target_parameters=1_000_000_000, kind="dense", experts=8),
            dict(target_parameters=1_000_000_000, kind="dense", moe_layer_frequency=2),
            dict(target_parameters=1_000_000_000, kind="dense", first_dense_layers=2),
            dict(target_parameters=1_000_000_000, kind="dense", shared_expert_ratio=0.5),
            dict(target_parameters=1_000_000_000, kind="moe", linear_attention_fraction=0.5),
            dict(target_parameters=1_000_000_000, kind="moe", linear_kind="mamba2"),
            dict(target_parameters=1_000_000_000, kind="moe", linear_attention_fraction=0.6, local_attention_fraction=0.5,
                 linear_kind="mamba2", sliding_window=1024),
            dict(target_parameters=1_000_000_000, kind="moe", local_attention_fraction=0.5),
            dict(target_parameters=1_000_000_000, kind="moe", local_attention_fraction=0.5, sliding_window=8),
            dict(target_parameters=1_000_000_000, kind="moe", shared_expert_ratio=5),
            dict(target_parameters=1_000_000_000, kind="moe", moe_layer_frequency=0),
            dict(target_parameters=1_000_000_000, kind="moe", mtp_modules=9),
            dict(target_parameters=1_000_000_000, kind="moe", qk_norm="yes"),
            dict(target_parameters=1_000_000_000, kind="moe", attention="mla", mla_kv_lora_rank=4),
        ]
        for options in bad:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    size_model(**options)
