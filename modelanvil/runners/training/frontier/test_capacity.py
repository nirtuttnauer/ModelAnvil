"""Largest model a set of connected GPU runtimes can train."""
from django.test import SimpleTestCase

from modelanvil.runners.training.frontier.capacity import MAX_CLUSTERS, suggest_capacity
from modelanvil.runners.training.frontier.planner import plan_training
from modelanvil.runners.training.frontier.sizing import MAX_TARGET, MIN_TARGET


def cluster(nodes=1, gpus=8, accelerator="h100-sxm-80", runtime="nebius", **extra):
    return {"accelerator": accelerator, "nodes": nodes, "gpus_per_node": gpus, "runtime": runtime, **extra}


class CapacityTests(SimpleTestCase):
    def test_memory_bound_advice_for_one_eight_gpu_node_is_self_consistent(self):
        advice = suggest_capacity([cluster()])
        row = advice["clusters"][0]
        dense, moe = row["largest_dense"], row["largest_moe"]
        self.assertIsNotNone(dense)
        self.assertIsNotNone(moe)
        for item in (dense, moe):
            self.assertTrue(MIN_TARGET <= item["target_parameters"] <= MAX_TARGET)
            self.assertEqual(item["summary"]["memory"]["fits"], True)
            self.assertLess(item["summary"]["memory"]["utilization"], 1.001)
            self.assertIn(item["limited_by"], ("memory", "ceiling", "wall_time", "cost"))
            # The suggested request reproduces a feasible plan.
            replay = plan_training(item["plan_request"]["model"], item["plan_request"]["training"],
                                   {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "nebius"})
            self.assertTrue(replay["feasible"])
            self.assertLess(replay["model"]["breakdown"]["total"], 100_000_000_000)
        self.assertEqual(dense["limited_by"], "memory")
        self.assertEqual(moe["limited_by"], "memory")
        self.assertGreater(dense["target_parameters"], 15_000_000_000)
        self.assertLess(dense["target_parameters"], 45_000_000_000)
        self.assertLess(moe["active_parameters"], moe["target_parameters"] / 5)
        self.assertEqual(advice["recommendation"]["cluster_index"], 0)
        self.assertEqual(advice["recommendation"]["limited_by"], "memory")
        self.assertFalse(advice["execution"]["frontier_execution_ready"])
        self.assertIn("distributed_pretraining", advice["execution"]["blocking_gaps"])

    def test_wall_time_ceiling_trades_dense_size_for_moe_and_shows_memory_ceiling(self):
        without = suggest_capacity([cluster()])["clusters"][0]
        advice = suggest_capacity([cluster()], constraints={"max_wall_days": 30})
        row = advice["clusters"][0]
        dense, moe = row["largest_dense"], row["largest_moe"]
        self.assertLessEqual(dense["summary"]["compute"]["wall_days"], 30)
        self.assertLessEqual(moe["summary"]["compute"]["wall_days"], 30)
        self.assertEqual(dense["limited_by"], "wall_time")
        self.assertLess(dense["target_parameters"], without["largest_dense"]["target_parameters"])
        self.assertGreater(moe["target_parameters"], dense["target_parameters"])
        self.assertEqual(moe["limited_by"], "memory")
        memory_ceiling = row["memory_only_max_dense"]
        self.assertIsNotNone(memory_ceiling)
        self.assertGreaterEqual(memory_ceiling["target_parameters"], without["largest_dense"]["target_parameters"] * 0.95)
        self.assertEqual(memory_ceiling["limited_by"], "memory")
        self.assertEqual(advice["recommendation"]["kind"], "moe")
        self.assertEqual(advice["recommendation"]["target_parameters"], moe["target_parameters"])

    def test_cost_ceiling_limits_the_suggestion(self):
        advice = suggest_capacity([cluster(accelerator="h200-sxm-141", nodes=8)], constraints={"max_cost_usd": 50_000, "max_wall_days": 60})
        row = advice["clusters"][0]
        for kind in ("dense", "moe"):
            item = row[f"largest_{kind}"]
            if item is not None:
                self.assertLessEqual(item["summary"]["compute"]["cost_usd"], 50_000)
        self.assertIsNotNone(row["largest_dense"])
        self.assertIn(row["limited_by"]["dense"], ("cost", "wall_time", "memory", "ceiling"))
        if row["largest_dense"]["limited_by"] != "ceiling":
            self.assertIn(row["limited_by"]["dense"], ("cost", "wall_time", "memory"))

    def test_multiple_clusters_recommend_the_largest_supported_model(self):
        advice = suggest_capacity([
            cluster(nodes=1, gpus=8, accelerator="a100-sxm-40", runtime="kubernetes"),
            cluster(nodes=128, gpus=8, accelerator="h200-sxm-141"),
            cluster(nodes=1, gpus=1, accelerator="a100-sxm-40", runtime="colab"),
        ])
        self.assertEqual([row["index"] for row in advice["clusters"]], [0, 1, 2])
        self.assertEqual(advice["recommendation"]["cluster_index"], 1)
        big = advice["clusters"][1]["largest_moe"]
        self.assertGreater(big["target_parameters"], 500_000_000_000)
        self.assertGreater(advice["clusters"][1]["largest_dense"]["target_parameters"], 100_000_000_000)
        self.assertIsNotNone(advice["clusters"][2]["largest_dense"])
        self.assertEqual(advice["clusters"][2]["runtime"], "colab")

    def test_tiny_time_and_cost_budget_returns_no_model_with_a_reason(self):
        advice = suggest_capacity([cluster(gpus=1, accelerator="a100-sxm-40", runtime="colab")],
                                  constraints={"max_wall_days": 0.001, "max_cost_usd": 0})
        row = advice["clusters"][0]
        self.assertIsNone(row["largest_dense"])
        self.assertIn(row["limited_by"]["dense"], ("wall_time", "cost"))
        self.assertIsNone(row["largest_moe"])
        self.assertIsNone(advice["recommendation"])

    def test_invalid_inputs_are_refused(self):
        for bad in ([], [{"accelerator": "h100-sxm-80", "nodes": 1, "runtime": "render"}],
                    [cluster(runtime="render")], [cluster(accelerator="h999")]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    suggest_capacity(bad)
        with self.assertRaises(ValueError):
            suggest_capacity([cluster()] * (MAX_CLUSTERS + 1))
        for bad in ({"unknown": 1}, {"max_wall_days": 0}, {"max_cost_usd": -1}, {"precision": "int4"},
                    {"sequence_length": 8192, "context": 4096}, {"tokens_per_active_param": 0}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    suggest_capacity([cluster()], constraints=bad)
