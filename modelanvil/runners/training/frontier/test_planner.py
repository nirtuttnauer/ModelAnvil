"""Frontier planner arithmetic, feasibility and honest gaps."""
from django.test import SimpleTestCase

from modelanvil.runners.training.frontier.catalog import ACCELERATORS, RUNTIMES
from modelanvil.runners.training.frontier.planner import candidates, plan_training
from modelanvil.runners.training.frontier.readiness import STAGES, blocking_gaps, readiness


def cluster(**values):
    return {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "kubernetes", **values}


class PlannerTests(SimpleTestCase):
    def test_pilot_fits_one_eight_gpu_node_with_data_parallel_fsdp(self):
        plan = plan_training("pilot", {"tokens": 40_000_000_000}, cluster(runtime="nebius"))
        self.assertTrue(plan["feasible"])
        self.assertEqual(plan["execution"]["status"], "plan_only")
        self.assertFalse(plan["execution"]["frontier_execution_ready"])
        self.assertEqual(plan["cluster"]["total_gpus"], 8)
        self.assertEqual(plan["parallel"]["data"], 8)
        self.assertEqual(plan["parallel"]["tensor"], 1)
        self.assertTrue(plan["memory"]["fits"])
        self.assertLess(plan["memory"]["utilization"], 1)
        self.assertEqual(plan["compute"]["steps"] * plan["compute"]["global_batch_tokens"], plan["compute"]["tokens_processed"])
        self.assertGreater(plan["compute"]["wall_hours"], 0)
        self.assertGreater(plan["compute"]["cost_usd"], 0)
        self.assertIn("distributed_pretraining", plan["execution"]["blocking_gaps"])

    def test_lab_70b_needs_more_than_one_node_and_uses_more_gpus(self):
        small = plan_training("lab", {"tokens": 100_000_000_000}, cluster(nodes=1, gpus_per_node=8))
        self.assertFalse(small["feasible"])
        self.assertTrue(small["advice"])
        self.assertGreater(small["memory"]["utilization"], 1)
        plan = plan_training("lab", {}, cluster(nodes=4, gpus_per_node=8))
        self.assertTrue(plan["feasible"])
        self.assertEqual(plan["parallel"]["data"], 32)
        self.assertLess(plan["memory"]["utilization"], 1)

    def test_frontier_tier_plans_on_a_128_node_h200_cluster(self):
        plan = plan_training("frontier", {}, cluster(accelerator="h200-sxm-141", nodes=128, runtime="nebius"))
        self.assertTrue(plan["feasible"])
        self.assertGreater(plan["model"]["breakdown"]["total"], 10 ** 12)
        self.assertGreater(plan["memory"]["gather_buffer_bytes"], 0)
        self.assertEqual(plan["compute"]["fsdp2_collective_bytes_per_rank_per_step"],
                         plan["model"]["breakdown"]["total"] * 8 * 1023 // 1024)
        self.assertGreater(plan["checkpoints"]["peak_storage_gib"], plan["checkpoints"]["storage_gib"])
        self.assertEqual(plan["cluster"]["total_gpus"], 1024)
        self.assertEqual(plan["compute"]["tokens"], 15_000_000_000_000)
        self.assertGreater(plan["compute"]["wall_days"], 100)
        self.assertGreater(plan["compute"]["cost_usd"], 1_000_000)
        self.assertGreater(plan["checkpoints"]["gib_per_checkpoint"], 1000)
        self.assertGreater(plan["data"]["shards_1gib"], 1000)
        self.assertLessEqual(plan["checkpoints"]["overhead_fraction"], 0.11)

    def test_small_frontier_cluster_is_refused_with_advice_and_fp8_halves_weight_memory(self):
        bf16 = plan_training("frontier", {}, cluster(accelerator="h200-sxm-141", nodes=8))
        self.assertFalse(bf16["feasible"])
        self.assertTrue(any("fp8" in tip for tip in bf16["advice"]))
        fp8 = plan_training("frontier", {"precision": "fp8", "activation_checkpointing": False},
                            cluster(accelerator="h200-sxm-141", nodes=8))
        self.assertLess(fp8["memory"]["weights_bytes"], bf16["memory"]["weights_bytes"])
        self.assertTrue(any("activation_checkpointing" in tip for tip in fp8["advice"]))
        with self.assertRaisesRegex(ValueError, "FP8"):
            plan_training("pilot", {"precision": "fp8"}, cluster(accelerator="a100-sxm-80"))

    def test_zero_stage_changes_memory_and_cost_scales_with_hourly_rate(self):
        base = dict(accelerator="h100-sxm-80", nodes=8, gpus_per_node=8, runtime="nebius")
        full = plan_training("lab", {"tokens": 2_000_000_000, "zero_stage": 3}, base)
        zero0 = plan_training("lab", {"tokens": 2_000_000_000, "zero_stage": 0}, base)
        self.assertLess(full["memory"]["optimizer_bytes"], zero0["memory"]["optimizer_bytes"])
        self.assertLess(full["memory"]["weights_bytes"], zero0["memory"]["weights_bytes"])
        cheap = plan_training("pilot", {"tokens": 1_000_000_000}, cluster(hourly_rate_per_gpu=1.0))
        pricey = plan_training("pilot", {"tokens": 1_000_000_000}, cluster(hourly_rate_per_gpu=4.0))
        self.assertAlmostEqual(pricey["compute"]["cost_usd"], cheap["compute"]["cost_usd"] * 4, delta=0.5)
        self.assertEqual(cheap["compute"]["gpu_hours"], pricey["compute"]["gpu_hours"])

    def test_explicit_parallel_layout_is_honoured_or_explained(self):
        plan = plan_training("lab", {"tokens": 1_000_000_000, "parallel": {"tensor": 4, "pipeline": 2}},
                             cluster(nodes=8, gpus_per_node=8))
        self.assertTrue(plan["feasible"])
        self.assertEqual(plan["parallel"]["layout"], "explicit")
        self.assertEqual((plan["parallel"]["tensor"], plan["parallel"]["pipeline"]), (4, 2))
        self.assertEqual(plan["parallel"]["data"], 8)
        for bad in ({"tensor": 3}, {"pipeline": 3}, {"context": 3}, {"tensor": 64}, {"expert": 2}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    plan_training("lab", {"parallel": bad}, cluster(nodes=8, gpus_per_node=8))

    def test_context_and_expert_parallelism_validate_against_the_shape(self):
        moe = plan_training("frontier-lite", {"tokens": 1_000_000_000, "parallel": {"expert": 8}, "sequence_length": 8192,
                                              "zero_stage": 1}, cluster(nodes=4, gpus_per_node=8))
        self.assertEqual(moe["parallel"]["expert"], 8)
        self.assertEqual(moe["parallel"]["data"] % 8, 0)
        self.assertEqual(moe["compute"]["sample_replicas"], moe["parallel"]["data"] // 8)
        self.assertEqual(moe["compute"]["global_batch_tokens"], 8192 * moe["compute"]["sample_replicas"])
        cp = plan_training("pilot", {"tokens": 1_000_000_000, "parallel": {"context": 4}, "sequence_length": 8192},
                           cluster(nodes=1, gpus_per_node=8))
        self.assertEqual(cp["parallel"]["context"], 4)
        self.assertEqual(cp["parallel"]["data"], 2)

    def test_auto_parallel_search_prefers_plain_fsdp_when_it_fits(self):
        layouts = candidates(*_candidate_args("pilot", 8))
        self.assertTrue(any(m["fits"] for m in layouts))
        self.assertEqual(layouts[0]["strategy"]["tensor"], 1)
        self.assertEqual(layouts[0]["strategy"]["pipeline"], 1)
        self.assertEqual(layouts[0]["strategy"]["data"], 8)

    def test_render_is_a_control_plane_not_a_gpu_runtime(self):
        plan = plan_training("pilot", {}, {"accelerator": "h100-sxm-80", "nodes": 1, "runtime": "render"})
        self.assertFalse(plan["feasible"])
        self.assertIsNone(plan["memory"])
        self.assertIsNone(plan["parallel"])
        self.assertTrue(any("not a GPU training runtime" in warning for warning in plan["warnings"]))
        self.assertIn("render", " ".join(plan["advice"]).lower())
        self.assertEqual(plan["cluster"]["total_gpus"], 0)

    def test_colab_and_runpod_are_pilot_runtimes_only(self):
        with self.assertRaisesRegex(ValueError, "at most 1"):
            plan_training("pilot", {}, {"accelerator": "a100-sxm-40", "nodes": 1, "gpus_per_node": 4, "runtime": "colab"})
        colab = plan_training("pilot", {"tokens": 1_000}, {"accelerator": "a100-sxm-40", "nodes": 1, "gpus_per_node": 1, "runtime": "colab"})
        self.assertTrue(any("pilot" in warning.lower() for warning in colab["warnings"]))
        runpod = plan_training("pilot", {"tokens": 1_000}, {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "runpod"})
        self.assertTrue(runpod["feasible"])
        self.assertTrue(any("pilot" in warning.lower() for warning in runpod["warnings"]))
        with self.assertRaisesRegex(ValueError, "multi-node"):
            plan_training("pilot", {"tokens": 1_000}, {"accelerator": "h100-sxm-80", "nodes": 2, "gpus_per_node": 8, "runtime": "runpod"})

    def test_tokens_default_from_active_parameters_and_validation_rejects_typos(self):
        plan = plan_training("pilot", {"tokens_per_active_param": 20}, cluster())
        self.assertEqual(plan["training"]["tokens"], 20 * plan["model"]["breakdown"]["active"])
        preset_default = plan_training("pilot", {}, cluster())
        self.assertEqual(preset_default["training"]["tokens"], 40_000_000_000)
        for bad in ({"tokns": 10}, {"tokens": 0}, {"zero_stage": 4}, {"precision": "int4"}, {"mfu": 2},
                    {"activation_checkpointing": "yes"}, {"unique_tokens": 10 ** 12, "tokens": 1000}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    plan_training("pilot", bad, cluster())
        for bad in ({"gpus_per_node": 0}, {"runtime": "quantum"}, {"accelerator": "h999", "nodes": 1, "runtime": "slurm"},
                    {"accelerator": "h100-sxm-80", "nodes": 1, "runtime": "nebius", "gpus_per_node": 16}, {"extra": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    plan_training("pilot", {}, bad)

    def test_epochs_over_unique_tokens_warn_and_checkpoint_number_is_consistent(self):
        plan = plan_training("pilot", {"tokens": 10_000_000_000, "unique_tokens": 1_000_000_000, "checkpoint_every_steps": 100},
                             cluster())
        self.assertEqual(plan["data"]["repeat"], 10)
        self.assertTrue(any("repeats" in warning for warning in plan["warnings"]))
        self.assertEqual(plan["checkpoints"]["every_steps"], 100)
        self.assertEqual(plan["checkpoints"]["count"], -(-plan["compute"]["steps"] // 100))

    def test_catalog_and_readiness_are_honest_and_complete(self):
        for accelerator in ACCELERATORS.values():
            self.assertGreater(accelerator["memory_gib"], 0)
            self.assertGreater(accelerator["bf16_tflops"], 0)
        self.assertFalse(RUNTIMES["render"]["can_train"])
        for runtime in ("nebius", "kubernetes", "slurm", "custom"):
            self.assertTrue(RUNTIMES[runtime]["multi_node"])
        self.assertIn("distributed_pretraining", blocking_gaps())
        states = {stage["id"]: stage["state"] for stage in STAGES}
        self.assertEqual(states["scaling_planning"], "implemented")
        self.assertEqual(states["distributed_pretraining"], "partial")
        self.assertEqual(states["scratch_pilot_pretraining"], "implemented")
        self.assertEqual(states["architecture_registry"], "partial")
        self.assertEqual(states["pretraining_recovery"], "partial")
        report = readiness()
        self.assertFalse(report["frontier_execution_ready"])
        self.assertEqual(report["blocking_gaps"], [stage["id"] for stage in STAGES if stage["blocks_execution"] and stage["state"] != "implemented"])


    def test_new_accelerators_and_runtimes_are_in_the_catalog(self):
        expected = {
            "h100-pcie-80": (80, 756.0, 1513.0, 2000, 350, 2.70),
            "h100-nvl-94": (94, 835.5, 1670.5, 3900, 400, 2.80),
            "h200-nvl-141": (141, 835.5, 1670.5, 4800, 600, 5.00),
            "l40-48": (48, 181.0, 362.0, 864, 300, 1.00),
            "rtx6000ada-48": (48, 91.1, 182.2, 960, 300, 2.00),
            "rtxpro6000-96": (96, 500.0, 1000.0, 1597, 600, 1.80),
            "b300-sxm-288": (288, 2250.0, 4500.0, 7700, 1100, 9.50),
            "gb200-nvl72-186": (186, 2500.0, 5000.0, 8000, 1200, 13.77),
            "gb300-nvl72-288": (288, 2500.0, 5000.0, 8000, 1400, 18.00),
            "mi325x-256": (256, 1307.4, 2614.9, 6000, 750, 3.80),
            "mi355x-288": (288, 2516.6, 5033.2, 8000, 1400, 8.60),
        }
        for accel_id, (memory, bf16, fp8, bw, power, price) in expected.items():
            with self.subTest(accelerator=accel_id):
                row = ACCELERATORS[accel_id]
                self.assertEqual(row["memory_gib"], memory)
                self.assertEqual(row["bf16_tflops"], bf16)
                self.assertEqual(row["fp8_tflops"], fp8)
                self.assertEqual(row["hbm_bandwidth_gbps"], bw)
                self.assertEqual(row["power_watts"], power)
                self.assertEqual(row["reference_usd_per_gpu_hour"], price)
                self.assertGreater(row["interconnect_gbps"], 0)
                self.assertTrue(row["skypilot_name"])
        for accel_id in ("gb200-nvl72-186", "gb300-nvl72-288"):
            self.assertEqual(ACCELERATORS[accel_id]["rack_nodes"], 18)
            self.assertEqual(ACCELERATORS[accel_id]["gpus_per_node"], 4)
        for accel_id in ("b300-sxm-288", "gb200-nvl72-186", "gb300-nvl72-288", "rtxpro6000-96", "mi355x-288"):
            self.assertGreater(ACCELERATORS[accel_id]["fp4_tflops"], 0)
        # Existing reference prices remain unchanged.
        self.assertEqual(ACCELERATORS["h100-sxm-80"]["reference_usd_per_gpu_hour"], 2.99)
        self.assertEqual(ACCELERATORS["h200-sxm-141"]["reference_usd_per_gpu_hour"], 3.99)
        self.assertEqual(ACCELERATORS["b200-sxm-180"]["reference_usd_per_gpu_hour"], 5.99)

        new_runtimes = {
            "skypilot", "runpod-clusters", "together-clusters", "lambda-1cc",
            "aws-sagemaker-hyperpod", "gcp-vertex", "azure-ml", "fluidstack", "crusoe",
            "coreweave-cks", "oci-hpc", "modal", "vast", "sfcompute", "dstack",
            "hyperstack", "digitalocean", "ibm-cloud", "scaleway", "verda", "prime-intellect",
            "tensorwave", "jarvislabs", "yotta", "e2e-networks", "ovhcloud", "nscale",
            "baseten", "fireworks", "genesiscloud",
        }
        self.assertTrue(new_runtimes <= set(RUNTIMES))
        required = ("name", "provider", "kind", "manifest", "multi_node", "max_gpus_per_node",
                    "default_gpus_per_node", "gpu_classes", "can_train", "pilot_only", "status", "note")
        for runtime_id, runtime in RUNTIMES.items():
            with self.subTest(runtime=runtime_id):
                self.assertRegex(runtime_id, r"^[a-z0-9][a-z0-9-]{0,39}$")
                for key in required:
                    self.assertIn(key, runtime)
                self.assertIn(runtime["status"], ("manifest_export", "control_plane"))
                self.assertTrue(set(runtime["gpu_classes"]) <= set(ACCELERATORS))
                if runtime["can_train"]:
                    self.assertTrue(runtime["gpu_classes"])
                    self.assertGreaterEqual(runtime["max_gpus_per_node"], 1)
        self.assertTrue({"nebius", "kubernetes", "slurm", "runpod", "colab", "render", "custom"} <= set(RUNTIMES))
        self.assertIn("mk8s", RUNTIMES["nebius"]["note"])
        self.assertIn("InfiniBand", RUNTIMES["nebius"]["note"])
        self.assertTrue({"b300-sxm-288", "gb200-nvl72-186", "gb300-nvl72-288", "rtxpro6000-96"}
                        <= set(RUNTIMES["nebius"]["gpu_classes"]))
        self.assertIn("runpod-clusters", RUNTIMES["runpod"]["note"])
        self.assertFalse(RUNTIMES["runpod-clusters"]["pilot_only"])
        self.assertTrue(RUNTIMES["runpod-clusters"]["multi_node"])
        self.assertEqual(RUNTIMES["skypilot"]["kind"], "skypilot")
        self.assertEqual(RUNTIMES["skypilot"]["manifest"], "skypilot-yaml")
        self.assertIn("h100-sxm-80", RUNTIMES["skypilot"]["gpu_classes"])
        self.assertEqual(RUNTIMES["vast"]["multi_node"], False)
        self.assertTrue(RUNTIMES["vast"]["pilot_only"])
        for custom_runtime in ("prime-intellect", "jarvislabs", "yotta", "e2e-networks",
                               "ovhcloud", "baseten", "fireworks", "genesiscloud"):
            self.assertEqual(RUNTIMES[custom_runtime]["kind"], "custom")
            self.assertEqual(RUNTIMES[custom_runtime]["manifest"], "custom-runner")
        self.assertIn("liquidation", RUNTIMES["genesiscloud"]["note"])

    def test_gb200_nvl72_defaults_to_four_gpu_trays_and_counts_full_domains(self):
        plan = plan_training("pilot", {"tokens": 1_000_000},
                             {"accelerator": "gb200-nvl72-186", "nodes": 18, "runtime": "kubernetes"})
        self.assertTrue(plan["feasible"])
        self.assertEqual(plan["cluster"]["gpus_per_node"], 4)
        self.assertEqual(plan["cluster"]["total_gpus"], 72)
        self.assertEqual(plan["cluster"]["rack_nodes"], 18)
        self.assertEqual(plan["cluster"]["nvlink_domains"], 1)
        self.assertFalse(any("partial NVL72" in warning for warning in plan["warnings"]))
        gb300 = plan_training("pilot", {"tokens": 1_000_000},
                              {"accelerator": "gb300-nvl72-288", "nodes": 18, "runtime": "coreweave-cks"})
        self.assertEqual(gb300["cluster"]["gpus_per_node"], 4)
        self.assertEqual(gb300["cluster"]["nvlink_domains"], 1)
        with self.assertRaisesRegex(ValueError, "at most 8"):
            plan_training("pilot", {"tokens": 1_000_000},
                          {"accelerator": "gb200-nvl72-186", "nodes": 18, "gpus_per_node": 16, "runtime": "kubernetes"})

    def test_partial_nvl72_domain_warns_but_stays_feasible(self):
        plan = plan_training("pilot", {"tokens": 1_000_000},
                             {"accelerator": "gb200-nvl72-186", "nodes": 4, "runtime": "kubernetes"})
        self.assertTrue(plan["feasible"])
        self.assertEqual(plan["cluster"]["gpus_per_node"], 4)
        self.assertEqual(plan["cluster"]["total_gpus"], 16)
        self.assertEqual(plan["cluster"]["rack_nodes"], 18)
        self.assertEqual(plan["cluster"]["nvlink_domains"], 0)
        self.assertTrue(any("partial NVL72 domain (18 nodes per 72-GPU rack)" in warning for warning in plan["warnings"]))

    def test_explicit_rack_nodes_requires_full_racks(self):
        good = plan_training("pilot", {"tokens": 1_000_000},
                             {"accelerator": "gb200-nvl72-186", "nodes": 36, "gpus_per_node": 4,
                              "rack_nodes": 18, "runtime": "kubernetes"})
        self.assertEqual(good["cluster"]["nvlink_domains"], 2)
        self.assertEqual(good["cluster"]["rack_nodes"], 18)
        for nodes, rack in ((4, 18), (18, 4), (3, 2)):
            with self.subTest(nodes=nodes, rack=rack):
                with self.assertRaisesRegex(ValueError, "rack_nodes"):
                    plan_training("pilot", {"tokens": 1_000},
                                  {"accelerator": "gb200-nvl72-186", "nodes": nodes, "gpus_per_node": 4,
                                   "rack_nodes": rack, "runtime": "kubernetes"})
        h100 = plan_training("pilot", {"tokens": 1_000_000},
                             {"accelerator": "h100-sxm-80", "nodes": 4, "gpus_per_node": 8,
                              "rack_nodes": 2, "runtime": "kubernetes"})
        self.assertEqual(h100["cluster"]["rack_nodes"], 2)
        self.assertEqual(h100["cluster"]["nvlink_domains"], 2)
        for bad in (0, 4097, "18"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    plan_training("pilot", {"tokens": 1_000},
                                  {"accelerator": "h100-sxm-80", "nodes": 2, "gpus_per_node": 8,
                                   "rack_nodes": bad, "runtime": "kubernetes"})

    def test_new_runtimes_validate_gpu_and_node_limits(self):
        runpod_clusters = plan_training("pilot", {"tokens": 1_000_000},
                                        {"accelerator": "h200-sxm-141", "nodes": 2, "gpus_per_node": 8,
                                         "runtime": "runpod-clusters"})
        self.assertTrue(runpod_clusters["feasible"])
        self.assertEqual(runpod_clusters["cluster"]["total_gpus"], 16)
        modal = plan_training("pilot", {"tokens": 1_000_000},
                              {"accelerator": "b300-sxm-288", "nodes": 2, "gpus_per_node": 8, "runtime": "modal"})
        self.assertEqual(modal["cluster"]["total_gpus"], 16)
        with self.assertRaisesRegex(ValueError, "at most 8"):
            plan_training("pilot", {"tokens": 1_000}, {"accelerator": "h100-sxm-80", "nodes": 1,
                                                       "gpus_per_node": 16, "runtime": "skypilot"})
        with self.assertRaisesRegex(ValueError, "multi-node"):
            plan_training("pilot", {"tokens": 1_000}, {"accelerator": "h100-sxm-80", "nodes": 2,
                                                       "gpus_per_node": 8, "runtime": "vast"})
        with self.assertRaisesRegex(ValueError, "at most 1"):
            plan_training("pilot", {"tokens": 1_000}, {"accelerator": "a100-sxm-40", "nodes": 1,
                                                       "gpus_per_node": 4, "runtime": "colab"})
        with self.assertRaisesRegex(ValueError, "does not support accelerator"):
            plan_training("pilot", {"tokens": 1_000}, {"accelerator": "h200-sxm-141", "nodes": 1,
                                                       "gpus_per_node": 1, "runtime": "colab"})
        with self.assertRaisesRegex(ValueError, "multi-node"):
            plan_training("pilot", {"tokens": 1_000}, {"accelerator": "h100-sxm-80", "nodes": 2,
                                                       "gpus_per_node": 8, "runtime": "runpod"})
        with self.assertRaisesRegex(ValueError, "does not support accelerator"):
            plan_training("pilot", {"tokens": 1_000}, {"accelerator": "gb200-nvl72-186", "nodes": 1,
                                                       "gpus_per_node": 4, "runtime": "azure-ml"})

    def test_zero_stage_changes_sharded_checkpoint_per_rank(self):
        base = {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "kubernetes"}
        zero0 = plan_training("pilot", {"tokens": 1_000_000, "zero_stage": 0}, base)
        zero3 = plan_training("pilot", {"tokens": 1_000_000, "zero_stage": 3}, base)
        self.assertGreater(zero3["checkpoints"]["sharded_bytes_per_rank"], 0)
        self.assertLess(zero3["checkpoints"]["sharded_bytes_per_rank"],
                        zero0["checkpoints"]["sharded_bytes_per_rank"])
        self.assertLess(zero3["memory"]["optimizer_bytes"], zero0["memory"]["optimizer_bytes"])
        self.assertAlmostEqual(zero3["checkpoints"]["sharded_gib_per_rank"],
                               round(zero3["checkpoints"]["sharded_bytes_per_rank"] / 1024 ** 3, 2), delta=0.01)
        self.assertAlmostEqual(zero0["checkpoints"]["sharded_gib_per_rank"],
                               round(zero0["checkpoints"]["sharded_bytes_per_rank"] / 1024 ** 3, 2), delta=0.01)


def _candidate_args(tier, world):
    from modelanvil.runners.training.frontier.planner import normalize_cluster, normalize_training
    from modelanvil.runners.training.frontier.spec import resolve_model
    spec, defaults = resolve_model(tier)
    training = normalize_training({**defaults, "tokens": 1000}, spec)
    shaped = normalize_cluster({"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": world, "runtime": "kubernetes"})
    return spec, training, shaped["accelerator"], world


class PatternPlannerTests(SimpleTestCase):
    def test_mla_hybrid_linear_and_interleaved_tiers_plan_and_fit(self):
        cases = [
            ("mla-moe", {"accelerator": "h200-sxm-141", "nodes": 64, "gpus_per_node": 8, "runtime": "nebius"}),
            ("hybrid-linear", {"accelerator": "h100-sxm-80", "nodes": 4, "gpus_per_node": 8, "runtime": "nebius"}),
            ("interleaved-moe", {"accelerator": "h100-sxm-80", "nodes": 16, "gpus_per_node": 8, "runtime": "nebius"}),
        ]
        plans = {}
        for tier, cluster in cases:
            with self.subTest(tier=tier):
                plan = plan_training(tier, {}, cluster)
                self.assertTrue(plan["feasible"], plan["advice"])
                plans[tier] = plan
        self.assertEqual(plans["mla-moe"]["model"]["spec"]["attention"], "mla")
        self.assertGreater(plans["mla-moe"]["model"]["spec"]["mtp_modules"], 0)
        self.assertLess(plans["mla-moe"]["model"]["breakdown"]["active"], plans["mla-moe"]["model"]["breakdown"]["total"] / 10)
        self.assertGreater(plans["hybrid-linear"]["model"]["breakdown"]["linear_attention_total"], 0)
        self.assertGreater(plans["hybrid-linear"]["model"]["spec"]["linear_attention_layers"], 0)
        config = plans["interleaved-moe"]["model"]["architecture_config"]
        self.assertEqual(config["sliding_window"], 8192)
        self.assertEqual(config["moe"]["moe_layer_frequency"], 2)

    def test_sized_pattern_models_flow_through_the_planner(self):
        plan = plan_training({"target_parameters": 30_000_000_000, "kind": "moe", "attention": "mla"},
                             {}, {"accelerator": "h100-sxm-80", "nodes": 4, "gpus_per_node": 8, "runtime": "nebius"})
        self.assertTrue(plan["feasible"])
        self.assertEqual(plan["model"]["spec"]["attention"], "mla")
        self.assertLess(plan["model"]["breakdown"]["total"], 31 * 10 ** 9)


class RecomputeAccountingTests(SimpleTestCase):
    def test_activation_checkpointing_charges_the_recompute_forward_pass(self):
        cluster_spec = {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "kubernetes"}
        checked = plan_training("pilot", {"tokens": 1_000_000_000}, cluster_spec)
        plain = plan_training("pilot", {"tokens": 1_000_000_000, "activation_checkpointing": False}, cluster_spec)
        self.assertAlmostEqual(checked["compute"]["recompute_factor"], 1.3333, places=4)
        self.assertEqual(plain["compute"]["recompute_factor"], 1.0)
        self.assertEqual(checked["compute"]["model_flops"], plain["compute"]["model_flops"])
        self.assertAlmostEqual(checked["compute"]["total_flops"] / plain["compute"]["total_flops"], 4 / 3, places=4)
        self.assertAlmostEqual(checked["compute"]["wall_days"] / plain["compute"]["wall_days"], 4 / 3, delta=0.01)
        self.assertLess(checked["memory"]["total_bytes"], plain["memory"]["total_bytes"])
