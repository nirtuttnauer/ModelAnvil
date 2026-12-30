"""Architecture arithmetic against known open model shapes and our own tiers."""
from django.test import SimpleTestCase

from modelanvil.runners.training.frontier.spec import (
    ModelSpec,
    TIERS,
    architecture_patterns,
    attention_kv_cache_bytes,
    breakdown,
    flops_per_token,
    kv_cache_bytes_per_token,
    layer_plan,
    preset,
    resolve_model,
    spec_digest,
    spec_from_dict,
    training_config,
)


class ModelSpecTests(SimpleTestCase):
    def test_known_open_dense_model_matches_published_parameter_count(self):
        # Llama 3 70B shape: ~70.6B parameters.
        spec = ModelSpec(name="llama3-70b", layers=80, hidden=8192, heads=64, kv_heads=8, head_dim=128,
                         intermediate=28672, vocab=128256, context=8192).validate()
        total = breakdown(spec)["total"]
        self.assertAlmostEqual(total / 1e9, 70.55, delta=0.1)
        self.assertEqual(breakdown(spec)["active"], total)

    def test_known_open_moe_model_separates_total_from_active_parameters(self):
        # Mixtral 8x7B shape: ~46.7B total, ~12.9B active per token.
        spec = ModelSpec(name="mixtral-8x7b", layers=32, hidden=4096, heads=32, kv_heads=8, head_dim=128,
                         intermediate=0, vocab=32000, context=32768, experts=8, active_experts=2,
                         expert_intermediate=14336).validate()
        counts = breakdown(spec)
        self.assertAlmostEqual(counts["total"] / 1e9, 46.7, delta=0.2)
        self.assertAlmostEqual(counts["active"] / 1e9, 12.9, delta=0.2)
        self.assertLess(counts["active"], counts["total"] / 3)
        self.assertEqual(counts["dense_total"] + counts["routed_expert_parameters"], counts["total"])

    def test_shared_experts_and_router_are_counted_and_tied_embeddings_share_the_head(self):
        moe = ModelSpec(layers=4, hidden=256, heads=4, kv_heads=2, head_dim=64, intermediate=0, vocab=1000,
                        context=512, experts=8, active_experts=2, expert_intermediate=512, shared_intermediate=128).validate()
        counts = breakdown(moe)
        self.assertEqual(counts["router_total"], 4 * 256 * 8)
        self.assertEqual(counts["shared_experts_total"], 4 * 3 * 256 * 128)
        tied = ModelSpec(layers=4, hidden=256, heads=4, kv_heads=2, head_dim=64, intermediate=512, vocab=1000,
                         context=512, tied=True).validate()
        untied = ModelSpec(layers=4, hidden=256, heads=4, kv_heads=2, head_dim=64, intermediate=512, vocab=1000,
                           context=512, tied=False).validate()
        self.assertEqual(breakdown(tied)["lm_head"], 0)
        self.assertEqual(breakdown(untied)["total"] - breakdown(tied)["total"], 256 * 1000)

    def test_tiers_are_labelled_planning_envelopes_with_expected_scale(self):
        self.assertEqual(breakdown(resolve_model("pilot")[0])["total"] // 10 ** 9, 1)
        frontier = preset("frontier")
        self.assertGreater(frontier["breakdown"]["total"], 10 ** 12)
        self.assertGreater(frontier["breakdown"]["active"], 40 * 10 ** 9)
        self.assertLess(frontier["breakdown"]["active"], frontier["breakdown"]["total"] / 10)
        self.assertTrue({"pilot", "lab", "frontier-lite", "frontier", "mla-moe", "hybrid-linear", "interleaved-moe"} <= set(TIERS))
        for tier, row in TIERS.items():
            with self.subTest(tier=tier):
                item = preset(tier)
                self.assertEqual(item["spec"]["name"], row["spec"].name)
                self.assertEqual(item["breakdown"]["active"] <= item["breakdown"]["total"], True)

    def test_flops_and_kv_cache_follow_the_definitions(self):
        spec = resolve_model("pilot")[0]
        counts = breakdown(spec)
        short = flops_per_token(spec, 1024)
        long = flops_per_token(spec, 8192)
        self.assertEqual(short, 6 * counts["active"] + 12 * spec.layers * spec.q_width * 1024)
        self.assertGreater(long, short)
        self.assertEqual(kv_cache_bytes_per_token(spec), 2 * spec.layers * spec.kv_width * 2)
        self.assertEqual(attention_kv_cache_bytes(spec, 1024, batch=2), kv_cache_bytes_per_token(spec) * 1024 * 2)

    def test_invalid_shapes_are_refused(self):
        base = dict(layers=4, hidden=256, heads=4, kv_heads=2, head_dim=64, intermediate=512, vocab=1000, context=512)
        bad = [
            {**base, "kv_heads": 3},
            {**base, "experts": 8, "active_experts": 9, "expert_intermediate": 128},
            {**base, "experts": 8, "active_experts": 2, "expert_intermediate": 0},
            {**base, "layers": 0},
            {**base, "vocab": 10},
            {**base, "heads": True},
            {**base, "extra": 1},
        ]
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    spec_from_dict(value)

    def test_training_config_is_stable_and_digest_tracks_changes(self):
        spec = resolve_model("frontier")[0]
        config = training_config(spec)
        self.assertEqual(config["attention"], "gqa")
        self.assertEqual(config["moe"]["num_experts"], 256)
        self.assertEqual(config["parameter_count_total"], breakdown(spec)["total"])
        self.assertEqual(spec_digest(spec), spec_digest(resolve_model("frontier")[0]))
        changed = ModelSpec(**{**spec.__dict__, "layers": spec.layers + 1}).validate()
        self.assertNotEqual(spec_digest(changed), spec_digest(spec))
        self.assertNotIn("intermediate_size", config)


class ArchitecturePatternTests(SimpleTestCase):
    """Support for modern pattern variants: MLA, sliding window, linear hybrids, MoE placement, MTP."""

    def test_mla_attention_counts_compressed_kv_and_uses_latent_dimensions(self):
        from modelanvil.runners.training.frontier.spec import attention_kv_cache_bytes, layer_plan, softmax_attention_parameters
        mla = ModelSpec(name="mla-small", layers=4, hidden=512, heads=8, kv_heads=0, head_dim=0, intermediate=1024,
                        vocab=1024, context=4096, attention="mla", mla_kv_lora_rank=128, mla_q_lora_rank=256,
                        mla_qk_nope_head_dim=128, mla_qk_rope_head_dim=64, mla_v_head_dim=128).validate()
        expected = (512 * 256 + 256 * 8 * 192) + (512 * (128 + 64) + 128 * 8 * (128 + 128)) + 8 * 128 * 512
        self.assertEqual(softmax_attention_parameters(mla), expected)
        counts = breakdown(mla)
        self.assertEqual(counts["attention_total"], 4 * expected)
        # Cache per token is the compressed latent plus the decoupled RoPE key, per layer.
        self.assertEqual(attention_kv_cache_bytes(mla, 1000, batch=1, element_bytes=2), 4 * (128 + 64) * 2 * 1000)
        self.assertEqual(kv_cache_bytes_per_token(mla, 2), 4 * (128 + 64) * 2)
        gqa = ModelSpec(layers=4, hidden=512, heads=8, kv_heads=8, head_dim=64, intermediate=1024, vocab=1024, context=4096).validate()
        self.assertLess(kv_cache_bytes_per_token(mla), kv_cache_bytes_per_token(gqa))
        short, long = flops_per_token(mla, 512), flops_per_token(mla, 4096)
        attention_term = 6 * mla.heads * (mla.mla_qk_nope_head_dim + mla.mla_qk_rope_head_dim + mla.mla_v_head_dim) * 4
        self.assertEqual(long - short, attention_term * (4096 - 512))
        self.assertEqual(layer_plan(mla)["global_attention_layers"], 4)
        with self.assertRaises(ValueError):
            ModelSpec(layers=4, hidden=512, heads=8, kv_heads=0, head_dim=0, intermediate=1024, vocab=1024, context=512, attention="mla").validate()
        with self.assertRaises(ValueError):
            ModelSpec(layers=4, hidden=512, heads=8, kv_heads=8, head_dim=64, intermediate=1024, vocab=1024, context=512, mla_kv_lora_rank=64).validate()

    def test_sliding_window_layers_cap_attention_flops_and_kv_cache(self):
        from modelanvil.runners.training.frontier.spec import attention_kv_cache_bytes
        base = dict(layers=8, hidden=256, heads=4, kv_heads=2, head_dim=64, intermediate=512, vocab=1000, context=8192)
        global_only = ModelSpec(**base).validate()
        hybrid = ModelSpec(**base, sliding_window=1024, local_attention_layers=6).validate()
        windowed = ModelSpec(**base, sliding_window=1024, local_attention_layers=8).validate()
        self.assertLess(flops_per_token(hybrid, 8192), flops_per_token(global_only, 8192))
        self.assertLess(flops_per_token(windowed, 8192), flops_per_token(hybrid, 8192))
        self.assertEqual(flops_per_token(hybrid, 512), flops_per_token(global_only, 512))
        self.assertEqual(flops_per_token(windowed, 512), flops_per_token(global_only, 512))
        self.assertEqual(flops_per_token(hybrid, 8192) - flops_per_token(hybrid, 512),
                         12 * hybrid.q_width * (2 * (8192 - 512) + 6 * (1024 - 512)))
        one = 2 * hybrid.kv_width * 2
        self.assertEqual(attention_kv_cache_bytes(hybrid, 8192), (2 * 8192 + 6 * 1024) * one)
        self.assertLess(kv_cache_bytes_per_token(hybrid), kv_cache_bytes_per_token(global_only))
        with self.assertRaises(ValueError):
            ModelSpec(**base, local_attention_layers=2).validate()
        with self.assertRaises(ValueError):
            ModelSpec(**base, sliding_window=1024, local_attention_layers=9).validate()

    def test_linear_attention_hybrid_layers_have_linear_cost_and_constant_state(self):
        from modelanvil.runners.training.frontier.spec import attention_kv_cache_bytes, linear_layer_parameters, linear_state_bytes_per_layer
        base = dict(layers=8, hidden=256, heads=4, kv_heads=2, head_dim=64, intermediate=512, vocab=1000, context=8192)
        full = ModelSpec(**base).validate()
        hybrid = ModelSpec(**base, linear_attention_layers=6, linear_kind="mamba2", linear_expand=2).validate()
        self.assertEqual(linear_layer_parameters(hybrid), 3 * 2 * 256 * 256 + 6 * 2 * 256)
        self.assertEqual(breakdown(hybrid)["linear_attention_total"], 6 * linear_layer_parameters(hybrid))
        self.assertGreater(breakdown(hybrid)["softmax_attention_total"], 0)
        self.assertEqual(layer_plan(hybrid)["linear_layers"], 6)
        self.assertEqual(layer_plan(hybrid)["global_attention_layers"], 2)
        # Two softmax layers keep the quadratic term; the six linear layers add none.
        self.assertEqual(flops_per_token(hybrid, 1024) - flops_per_token(hybrid, 256), 12 * hybrid.q_width * 2 * (1024 - 256))
        state = linear_state_bytes_per_layer(hybrid, 2)
        self.assertGreater(state, 0)
        cache_small = attention_kv_cache_bytes(hybrid, 256)
        cache_big = attention_kv_cache_bytes(hybrid, 4096)
        self.assertEqual(cache_big - cache_small, 2 * (2 * hybrid.kv_width * 2) * (4096 - 256))
        self.assertLess(kv_cache_bytes_per_token(hybrid), kv_cache_bytes_per_token(full))
        all_linear = ModelSpec(**base, linear_attention_layers=8, linear_kind="gated_deltanet").validate()
        self.assertEqual(flops_per_token(all_linear, 4096), 6 * breakdown(all_linear)["active"])
        self.assertEqual(attention_kv_cache_bytes(all_linear, 4096), 8 * linear_state_bytes_per_layer(all_linear, 2))
        explicit = ModelSpec(**base, linear_attention_layers=1, linear_kind="lightning", linear_state_bytes=999).validate()
        self.assertEqual(linear_state_bytes_per_layer(explicit), 999)
        for bad in (dict(linear_attention_layers=2), dict(linear_kind="mamba2"),
                    dict(linear_attention_layers=2, linear_kind="mystery")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ModelSpec(**base, **bad).validate()

    def test_moe_placement_shared_experts_mtp_qk_norm_and_sinks(self):
        base = dict(layers=12, hidden=256, heads=4, kv_heads=4, head_dim=64, intermediate=1024, vocab=1000, context=1024)
        moe_base = {key: value for key, value in base.items() if key != "intermediate"}
        dense = ModelSpec(**base).validate()
        all_moe = ModelSpec(**moe_base, intermediate=0, experts=8, active_experts=2, expert_intermediate=256).validate()
        interleaved = ModelSpec(**moe_base, intermediate=1024, experts=8, active_experts=2, expert_intermediate=256, moe_layer_frequency=2).validate()
        leading = ModelSpec(**moe_base, intermediate=1024, experts=8, active_experts=2, expert_intermediate=256, first_dense_layers=3).validate()
        self.assertEqual(layer_plan(all_moe)["moe_layers"], 12)
        self.assertEqual((layer_plan(interleaved)["moe_layers"], layer_plan(interleaved)["dense_layers"]), (6, 6))
        self.assertEqual((layer_plan(leading)["moe_layers"], layer_plan(leading)["dense_layers"]), (9, 3))
        self.assertLess(breakdown(interleaved)["active"], breakdown(interleaved)["total"])
        self.assertLess(breakdown(interleaved)["active"], breakdown(dense)["active"])
        self.assertNotEqual(breakdown(interleaved)["active"], breakdown(all_moe)["active"])
        self.assertGreater(breakdown(interleaved)["total"], breakdown(dense)["total"])
        self.assertLess(breakdown(interleaved)["total"], breakdown(leading)["total"])
        shared = ModelSpec(**moe_base, intermediate=0, experts=8, active_experts=2, expert_intermediate=256, shared_intermediate=128).validate()
        self.assertEqual(breakdown(shared)["total"] - breakdown(all_moe)["total"], 12 * 3 * 256 * 128)
        self.assertEqual(breakdown(shared)["router_total"], 12 * 256 * 8)
        normed = ModelSpec(**base, qk_norm=True, attention_sinks=True).validate()
        self.assertEqual(breakdown(normed)["total"] - breakdown(dense)["total"], 12 * (2 * 64 + 4))
        mtp = ModelSpec(**base, mtp_modules=2).validate()
        self.assertEqual(breakdown(mtp)["active"], breakdown(dense)["active"])
        self.assertGreater(breakdown(mtp)["total"], breakdown(dense)["total"])
        self.assertEqual(breakdown(mtp)["mtp_total"], 2 * (breakdown(dense)["softmax_attention_per_layer"] + 3 * 256 * 1024 + 2 * 256 + 2 * 256 * 256))
        for bad in (dict(intermediate=0, experts=8, active_experts=2, expert_intermediate=256, first_dense_layers=1),
                    dict(experts=8, active_experts=2, expert_intermediate=256, moe_layer_frequency=0),
                    dict(first_dense_layers=1)):
            with self.subTest(bad=bad):
                fields = {**base, **bad}
                if fields.get("experts", 1) > 1 and bad.get("moe_layer_frequency") == 0:
                    fields = {**fields, "intermediate": 0}
                with self.assertRaises(ValueError):
                    ModelSpec(**fields).validate()

    def test_pattern_tiers_and_architecture_document(self):
        from modelanvil.runners.training.frontier.spec import architecture_patterns, training_config
        mla = preset("mla-moe")
        self.assertGreater(mla["breakdown"]["total"], 6.5 * 10 ** 11)
        self.assertLess(mla["breakdown"]["active"], 4.5 * 10 ** 10)
        self.assertIn("mla", mla["patterns"])
        self.assertIn("multi-token-prediction", mla["patterns"])
        self.assertLess(mla["kv_cache_bytes_per_token"], 100_000)
        hybrid = preset("hybrid-linear")
        self.assertEqual(hybrid["spec"]["linear_attention_layers"], 36)
        self.assertIn("linear-attention-hybrid", hybrid["patterns"])
        interleaved = preset("interleaved-moe")
        self.assertIn("interleaved-moe", interleaved["patterns"])
        self.assertIn("sliding-window", interleaved["patterns"])
        self.assertEqual(interleaved["spec"]["sliding_window"], 8192)
        config = training_config(resolve_model("mla-moe")[0])
        self.assertEqual(config["attention"], "mla")
        self.assertEqual(config["mla"]["kv_lora_rank"], 512)
        self.assertEqual(config["moe"]["first_dense_layers"], 3)
        self.assertEqual(config["mtp_modules"], 1)
        hybrid_config = training_config(resolve_model("hybrid-linear")[0])
        self.assertEqual(hybrid_config["linear_attention"]["kind"], "gated_deltanet")
        self.assertEqual(hybrid_config["architecture"], "hybrid_decoder_only_transformer")
        local_config = training_config(resolve_model("interleaved-moe")[0])
        self.assertEqual(local_config["global_attention_layers"], 24)
        self.assertTrue(local_config["qk_norm"])
        self.assertIn("dense", architecture_patterns(resolve_model("pilot")[0]))


class ModernPatternTests(SimpleTestCase):
    def test_k_eq_v_and_kv_sharing_shrink_cache_and_kv_projections(self):
        from modelanvil.runners.training.frontier.spec import attention_kv_cache_bytes, layer_plan, softmax_attention_parameters
        base = dict(layers=8, hidden=256, heads=4, kv_heads=4, head_dim=64, intermediate=512, vocab=1000, context=4096)
        plain = ModelSpec(**base).validate()
        same = ModelSpec(**base, k_eq_v=True).validate()
        shared = ModelSpec(**base, kv_shared_layers=3).validate()
        self.assertEqual(attention_kv_cache_bytes(same, 1000), attention_kv_cache_bytes(plain, 1000) // 2)
        self.assertEqual(softmax_attention_parameters(same), softmax_attention_parameters(plain) - 256 * 256)
        self.assertEqual(attention_kv_cache_bytes(shared, 1000), (8 - 3) * attention_kv_cache_bytes(plain, 1000) // 8)
        self.assertEqual(softmax_attention_parameters(shared, kv_owner=False), softmax_attention_parameters(plain) - 2 * 256 * 256)
        self.assertEqual(layer_plan(shared)["shared_kv_layers"], 3)
        spec = ModelSpec(**base, kv_shared_layers=3).validate()
        self.assertEqual(breakdown(spec)["attention_total"], 5 * softmax_attention_parameters(spec) + 3 * softmax_attention_parameters(spec, kv_owner=False))
        with self.assertRaises(ValueError):
            ModelSpec(**base, kv_shared_layers=8).validate()
        with self.assertRaises(ValueError):
            ModelSpec(layers=4, hidden=256, heads=4, kv_heads=0, head_dim=0, intermediate=512, vocab=1000, context=512,
                      attention="mla", mla_kv_lora_rank=64, mla_qk_nope_head_dim=64, mla_qk_rope_head_dim=32,
                      mla_v_head_dim=64, k_eq_v=True).validate()

    def test_norms_and_bias_flags_add_exactly_their_parameters(self):
        base = dict(layers=4, hidden=256, heads=4, kv_heads=2, head_dim=64, intermediate=512, vocab=1000, context=1024)
        plain = breakdown(ModelSpec(**base).validate())["total"]
        sandwich = breakdown(ModelSpec(**base, sandwich_norm=True).validate())["total"]
        out_bias = breakdown(ModelSpec(**base, output_bias=True).validate())["total"]
        biases = breakdown(ModelSpec(**base, attention_bias=True, output_bias=True).validate())["total"]
        mlp_bias = breakdown(ModelSpec(**base, mlp_bias=True).validate())["total"]
        self.assertEqual(sandwich - plain, 4 * 2 * 256)
        self.assertEqual(out_bias - plain, 4 * 256)
        self.assertEqual(biases - plain, 4 * (256 + 2 * 128 + 256))
        self.assertEqual(mlp_bias - plain, 4 * 3 * 256)
        dense_mlp = ModelSpec(**base, mlp_bias=True).validate()
        self.assertEqual(breakdown(dense_mlp)["mlp_total"], 4 * (3 * 256 * 512 + 3 * 256))

    def test_layer_inventories_express_per_layer_attention_and_ffn_layouts(self):
        from modelanvil.runners.training.frontier.spec import layer_plan
        base = dict(layers=8, hidden=256, heads=4, kv_heads=2, head_dim=64, intermediate=512, vocab=1000, context=4096)
        hybrid = ModelSpec(**base, attention_pattern="mglmglgg", linear_attention_layers=2, local_attention_layers=2,
                           sliding_window=512, linear_kind="gated_deltanet").validate()
        plan = layer_plan(hybrid)
        self.assertEqual((plan["linear_layers"], plan["local_attention_layers"], plan["global_attention_layers"]), (2, 2, 4))
        with self.assertRaises(ValueError):
            ModelSpec(**base, attention_pattern="gggggggm", linear_attention_layers=0, linear_kind="none").validate()
        with self.assertRaises(ValueError):
            ModelSpec(**base, attention_pattern="ggl" + "g" * 5, local_attention_layers=0, sliding_window=512).validate()
        moe_base = {key: value for key, value in base.items() if key != "intermediate"}
        alternating = ModelSpec(**moe_base, intermediate=512, experts=8, active_experts=1, expert_intermediate=128,
                                ffn_pattern="dmdmdmdm").validate()
        plan = layer_plan(alternating)
        self.assertEqual((plan["dense_layers"], plan["moe_layers"]), (4, 4))
        self.assertIn("interleaved-moe", architecture_patterns(alternating))
        deepseek_like = ModelSpec(**moe_base, intermediate=512, experts=8, active_experts=1, expert_intermediate=128,
                                  ffn_pattern="dddmmmmm").validate()
        self.assertEqual(layer_plan(deepseek_like)["moe_layers"], 5)
        self.assertIn("ffn-inventory", architecture_patterns(deepseek_like))
        with self.assertRaises(ValueError):
            ModelSpec(**moe_base, intermediate=0, experts=8, active_experts=1, expert_intermediate=128,
                      ffn_pattern="dmdmdmdm").validate()
        with self.assertRaises(ValueError):
            ModelSpec(**base, experts=8, active_experts=1, expert_intermediate=128, ffn_pattern="dddddddd").validate()
        with self.assertRaises(ValueError):
            ModelSpec(**moe_base, intermediate=512, experts=8, active_experts=1, expert_intermediate=128,
                      ffn_pattern="dmdmdmdm", first_dense_layers=1).validate()

    def test_extra_parameter_buckets_count_in_total_only(self):
        spec = ModelSpec(layers=4, hidden=256, heads=4, kv_heads=2, head_dim=64, intermediate=512, vocab=1000,
                         context=1024, encoder_parameters=123_456, engram_parameters=7_890, mtp_modules=1).validate()
        counts = breakdown(spec)
        plain = breakdown(ModelSpec(layers=4, hidden=256, heads=4, kv_heads=2, head_dim=64, intermediate=512,
                                    vocab=1000, context=1024).validate())
        self.assertEqual(counts["encoder_total"], 123_456)
        self.assertEqual(counts["engram_total"], 7_890)
        self.assertEqual(counts["backend_total"] if "backend_total" in counts else counts["backbone_total"], plain["total"])
        self.assertEqual(counts["total"], plain["total"] + counts["mtp_total"] + 123_456 + 7_890)
        self.assertEqual(counts["active"], plain["active"])
        config = training_config(spec)
        self.assertEqual(config["encoder_parameters"], 123_456)
        self.assertEqual(config["engram_parameters"], 7_890)
        self.assertIn("multimodal-encoder", architecture_patterns(spec))
        self.assertIn("conditional-memory", architecture_patterns(spec))

    def test_nope_mla_drops_the_rope_key_from_cache(self):
        from modelanvil.runners.training.frontier.spec import attention_kv_cache_bytes
        rope = ModelSpec(layers=4, hidden=512, heads=8, kv_heads=0, head_dim=0, intermediate=1024, vocab=1024,
                         context=4096, attention="mla", mla_kv_lora_rank=128, mla_q_lora_rank=256,
                         mla_qk_nope_head_dim=128, mla_qk_rope_head_dim=64, mla_v_head_dim=128).validate()
        nope = ModelSpec(**{**rope.__dict__, "mla_qk_rope_head_dim": 0}).validate()
        self.assertEqual(attention_kv_cache_bytes(nope, 1000), 4 * 128 * 2 * 1000)
        self.assertEqual(kv_cache_bytes_per_token(nope), 4 * 128 * 2)
        self.assertLess(attention_kv_cache_bytes(nope, 1000), attention_kv_cache_bytes(rope, 1000))
