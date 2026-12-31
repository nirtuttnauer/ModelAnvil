"""Rendered Kubernetes submissions for the distributed trainer: real command, explicit operator-gated submit."""
from types import SimpleNamespace

from django.test import SimpleTestCase

from modelanvil.runners.training.frontier.planner import plan_training
from modelanvil.runners.training.frontier.submission import render_k8s_submission, submit_k8s, trainer_command, trainer_supports_plan

CLUSTER = {"accelerator": "h100-sxm-80", "nodes": 2, "gpus_per_node": 8, "runtime": "nebius"}
MASTER = "frontier-run-trainer-0-0.frontier-run-trainer-0.default.svc.cluster.local"


def pilot_plan(**training):
    return plan_training("pilot", {"tokens": 1_000_000, **training}, CLUSTER)


class SubmissionTests(SimpleTestCase):
    def test_trainer_command_matches_plan_shape_and_is_refused_for_unimplemented_patterns(self):
        plan = pilot_plan()
        command = trainer_command(plan, corpus_manifest="/data/corpus/manifest.json", output_dir="/data/run")
        self.assertIn("scripts/frontier_distributed_pretrain.py", command)
        self.assertIn("--corpus-manifest /data/corpus/manifest.json", command)
        self.assertIn(f"--steps {plan['compute']['steps']}", command)
        self.assertIn("--sequence-length 4096", command)
        self.assertIn("--micro-batch-size 1", command)
        self.assertIn("--gradient-accumulation-steps 1", command)
        self.assertTrue(command.startswith("scripts/frontier_distributed_pretrain.py "))
        self.assertIn("--strategy fsdp2", command)
        self.assertIn("--activation-checkpointing", command)
        self.assertIn("--world-size 16", command)
        self.assertIn("--precision bf16", command)
        self.assertIn(f"--checkpoint-every {plan['checkpoints']['every_steps']}", command)
        self.assertTrue(trainer_supports_plan(plan)[0])
        self.assertNotIn("--activation-checkpointing", trainer_command(pilot_plan(activation_checkpointing=False)))
        for options in ({"learning_rate": float("nan")}, {"learning_rate": 0}, {"checkpoint_every": -1}):
            with self.assertRaises(ValueError):
                trainer_command(plan, **options)
        ddp = trainer_command(pilot_plan(zero_stage=0))
        self.assertIn("--strategy ddp", ddp)
        tensor = pilot_plan(zero_stage=0, parallel={"tensor": 2})
        self.assertEqual(tensor["parallel"]["tensor"], 2)
        self.assertTrue(trainer_supports_plan(tensor)[0])
        tensor_command = trainer_command(tensor)
        self.assertIn("--strategy tensor", tensor_command)
        self.assertIn("--tp-size 2", tensor_command)
        self.assertNotIn("--strategy fsdp", tensor_command)
        tensor_zero = pilot_plan(zero_stage=3, parallel={"tensor": 2})
        ok, reasons = trainer_supports_plan(tensor_zero)
        self.assertFalse(ok)
        self.assertTrue(any("ZeRO-3" in reason for reason in reasons), reasons)
        with self.assertRaisesRegex(ValueError, "ZeRO-3"):
            trainer_command(tensor_zero)
        pipeline = pilot_plan(zero_stage=0, parallel={"pipeline": 2})
        ok, reasons = trainer_supports_plan(pipeline)
        self.assertTrue(ok, reasons)
        self.assertIn("--strategy pipeline", trainer_command(pipeline))
        context = pilot_plan(zero_stage=0, parallel={"context": 2})
        self.assertEqual(context["parallel"]["context"], 2)
        self.assertTrue(trainer_supports_plan(context)[0])
        context_command = trainer_command(context)
        self.assertIn("--strategy context", context_command)
        self.assertIn("--cp-size 2", context_command)
        context_zero = pilot_plan(zero_stage=3, parallel={"context": 2})
        ok, reasons = trainer_supports_plan(context_zero)
        self.assertFalse(ok)
        self.assertTrue(any("context parallelism combined with ZeRO-3" in reason for reason in reasons), reasons)
        with self.assertRaisesRegex(ValueError, "context parallelism combined with ZeRO-3"):
            trainer_command(context_zero)
        combined = pilot_plan(zero_stage=0, parallel={"tensor": 2, "context": 2})
        self.assertEqual((combined["parallel"]["tensor"], combined["parallel"]["context"]), (2, 2))
        ok, reasons = trainer_supports_plan(combined)
        self.assertTrue(ok, reasons)
        combined_command = trainer_command(combined)
        self.assertIn("--strategy context", combined_command)
        self.assertIn("--cp-size 2", combined_command)
        self.assertIn("--tp-size 2", combined_command)
        combined_bad_world = {**combined, "cluster": {**combined["cluster"], "world_size": 6},
                             "parallel": {**combined["parallel"], "data": 0}}
        ok, reasons = trainer_supports_plan(combined_bad_world)
        self.assertFalse(ok)
        self.assertTrue(any("context times tensor parallelism" in reason for reason in reasons), reasons)
        pipeline = pilot_plan(zero_stage=0, parallel={"pipeline": 2, "tensor": 1, "context": 1, "expert": 1})
        self.assertEqual(pipeline["parallel"]["pipeline"], 2)
        ok, reasons = trainer_supports_plan(pipeline)
        self.assertTrue(ok, reasons)
        pipeline_command = trainer_command(pipeline)
        self.assertIn("--strategy pipeline", pipeline_command)
        self.assertIn("--pp-size 2", pipeline_command)
        pipeline_zero = pilot_plan(zero_stage=3, parallel={"pipeline": 2, "tensor": 1, "context": 1, "expert": 1})
        ok, reasons = trainer_supports_plan(pipeline_zero)
        self.assertFalse(ok)
        self.assertTrue(any("pipeline parallelism combined with ZeRO-3" in reason for reason in reasons), reasons)
        pipeline_moe = {**pipeline, "model": {**pipeline["model"], "spec": {**pipeline["model"]["spec"], "experts": 4}}}
        ok, reasons = trainer_supports_plan(pipeline_moe)
        self.assertTrue(ok, reasons)
        combined_layout = pilot_plan(zero_stage=0, parallel={"pipeline": 2, "tensor": 2, "context": 1, "expert": 1})
        self.assertEqual((combined_layout["parallel"]["pipeline"], combined_layout["parallel"]["tensor"]), (2, 2))
        ok, reasons = trainer_supports_plan(combined_layout)
        self.assertTrue(ok, reasons)
        combined_command = trainer_command(combined_layout)
        self.assertIn("--strategy pipeline", combined_command)
        self.assertIn("--pp-size 2", combined_command)
        self.assertIn("--tp-size 2", combined_command)
        bad_world = {**combined_layout, "cluster": {**combined_layout["cluster"], "world_size": 6},
                     "parallel": {**combined_layout["parallel"], "data": 0}}
        ok, reasons = trainer_supports_plan(bad_world)
        self.assertFalse(ok)
        self.assertTrue(any("pipeline stages times tensor parallelism" in reason for reason in reasons), reasons)
        pipeline_context = {**pipeline, "parallel": {**pipeline["parallel"], "context": 2}}
        ok, reasons = trainer_supports_plan(pipeline_context)
        self.assertFalse(ok)
        self.assertTrue(any("combined pipeline with context" in reason for reason in reasons), reasons)
        import copy
        frontier = copy.deepcopy(plan_training("frontier", {"tokens": 1_000_000},
                                               {"accelerator": "h200-sxm-141", "nodes": 128, "gpus_per_node": 8, "runtime": "nebius"}))
        zero_frontier = copy.deepcopy(frontier)
        zero_frontier["parallel"]["expert"] = 2
        ok, reasons = trainer_supports_plan(zero_frontier)
        self.assertFalse(ok)
        self.assertTrue(any("expert parallelism combined with ZeRO-3" in reason for reason in reasons), reasons)
        frontier["training"]["zero_stage"] = 0
        frontier["parallel"]["expert"] = 2
        ok, reasons = trainer_supports_plan(frontier)
        self.assertTrue(ok, reasons)
        expert_command = trainer_command(frontier)
        self.assertIn("--strategy expert", expert_command)
        self.assertIn("--ep-size 2", expert_command)
        expert_tensor = copy.deepcopy(frontier)
        expert_tensor["parallel"]["tensor"] = 2
        ok, reasons = trainer_supports_plan(expert_tensor)
        self.assertTrue(ok, reasons)
        expert_tensor_command = trainer_command(expert_tensor)
        self.assertIn("--strategy expert", expert_tensor_command)
        self.assertIn("--ep-size 2", expert_tensor_command)
        self.assertIn("--tp-size 2", expert_tensor_command)
        expert_bad_world = copy.deepcopy(expert_tensor)
        expert_bad_world["cluster"]["world_size"] = 6
        ok, reasons = trainer_supports_plan(expert_bad_world)
        self.assertFalse(ok)
        self.assertTrue(any("expert times tensor parallelism" in reason for reason in reasons), reasons)
        expert_context = copy.deepcopy(frontier)
        expert_context["parallel"]["context"] = 2
        ok, reasons = trainer_supports_plan(expert_context)
        self.assertFalse(ok)
        self.assertTrue(any("combined expert with context" in reason for reason in reasons), reasons)
        dense_expert = pilot_plan(zero_stage=0)
        dense_expert["parallel"]["expert"] = 2
        ok, reasons = trainer_supports_plan(dense_expert)
        self.assertFalse(ok)
        self.assertTrue(any("needs a MoE model" in reason for reason in reasons), reasons)
        with self.assertRaisesRegex(ValueError, "absolute cluster paths"):
            trainer_command(plan, corpus_manifest="relative/path")
        # Patterns the runtime does not implement are refused before rendering.
        mla = plan_training("mla-moe", {"tokens": 1_000_000}, {"accelerator": "h200-sxm-141", "nodes": 64, "gpus_per_node": 8, "runtime": "nebius"})
        ok, reasons = trainer_supports_plan(mla)
        self.assertFalse(ok)
        self.assertTrue(any("MLA" in reason for reason in reasons))
        with self.assertRaisesRegex(ValueError, "MLA"):
            trainer_command(mla)
        linear = plan_training("hybrid-linear", {"tokens": 1_000_000}, {"accelerator": "h100-sxm-80", "nodes": 4, "gpus_per_node": 8, "runtime": "nebius"})
        with self.assertRaisesRegex(ValueError, "linear_attention_layers"):
            trainer_command(linear)
        interleaved = plan_training("interleaved-moe", {"tokens": 1_000_000}, {"accelerator": "h100-sxm-80", "nodes": 16, "gpus_per_node": 8, "runtime": "nebius"})
        with self.assertRaises(ValueError):
            trainer_command(interleaved)
        media = plan_training("image-frontier", {"samples": 10}, CLUSTER)
        self.assertFalse(trainer_supports_plan(media)[0])
        with self.assertRaisesRegex(ValueError, "generative media"):
            trainer_command(media)
        fp8 = plan_training("pilot", {"tokens": 1_000_000, "precision": "fp8"},
                            {"accelerator": "h200-sxm-141", "nodes": 1, "gpus_per_node": 8, "runtime": "nebius"})
        with self.assertRaisesRegex(ValueError, "precision"):
            trainer_command(fp8)
        # The frontier tier is dense/MoE with no unsupported pattern flags: it is expressible for the runtime.
        frontier = plan_training("frontier", {"tokens": 1_000_000}, {"accelerator": "h200-sxm-141", "nodes": 128, "gpus_per_node": 8, "runtime": "nebius"})
        self.assertTrue(trainer_supports_plan(frontier)[0])

    def test_optional_shared_claim_mounts_at_the_corpus_and_checkpoint_root(self):
        plan = pilot_plan()
        rendered = render_k8s_submission(plan, image="test:1", master_addr=MASTER, data_claim="cluster-data")
        manifest = rendered["files"]["k8s-jobset.yaml"]
        self.assertEqual(manifest.count("name: shared"), 2)
        self.assertIn("mountPath: /data", manifest)
        self.assertIn('claimName: "cluster-data"', manifest)
        self.assertNotIn("python scripts/frontier_distributed_pretrain.py", manifest)
        self.assertNotIn("hostname | sed", manifest)
        for value in ("/data/../elsewhere", "/other/data", "/data-alt"):
            with self.assertRaisesRegex(ValueError, "under /data"):
                render_k8s_submission(plan, image="test:1", master_addr=MASTER, data_claim="shared", output_dir=value)
        for value in ("../data", "bad name", "", "ok\nextra: true"):
            with self.assertRaisesRegex(ValueError, "data_claim"):
                render_k8s_submission(plan, image="test:1", master_addr=MASTER, data_claim=value)

    def test_rendered_k8s_jobset_runs_the_real_trainer_and_still_requires_explicit_submit(self):
        plan = pilot_plan()
        rendered = render_k8s_submission(plan, image="registry.example/modelanvil-trainer:0.1", master_addr=MASTER,
                                         corpus_manifest="/data/corpus/manifest.json", output_dir="/data/run",
                                         job_name="pilot-run", learning_rate=0.0005, checkpoint_every=25)
        self.assertEqual(rendered["runtime"], "kubernetes")
        self.assertFalse(rendered["submitted"])
        self.assertEqual(rendered["execution"]["status"], "rendered_not_submitted")
        self.assertFalse(rendered["execution"]["template_only"])
        manifest = rendered["files"]["k8s-jobset.yaml"]
        self.assertNotIn("value: REPLACE_ME", manifest)
        self.assertNotIn("image: REPLACE_WITH_TRAINER_IMAGE", manifest)
        self.assertIn("kind: JobSet", manifest)
        self.assertIn("image: registry.example/modelanvil-trainer:0.1", manifest)
        self.assertIn(MASTER, manifest)
        self.assertIn("scripts/frontier_distributed_pretrain.py", manifest)
        self.assertIn("--corpus-manifest /data/corpus/manifest.json", manifest)
        self.assertIn("--learning-rate 0.0005", manifest)
        self.assertIn("--checkpoint-every 25", manifest)
        self.assertIn("--strategy fsdp2", manifest)
        self.assertIn("replicas: 2", manifest)
        self.assertIn("nvidia.com/gpu: \"8\"", manifest)
        self.assertEqual(rendered["submit"]["argv"], ["kubectl", "apply", "-f", "-"])
        self.assertEqual(rendered["submit"]["stdin"], manifest)
        self.assertTrue(any("NODE_RANK" in note for note in rendered["notes"]))
        for bad in ({"image": "bad image"}, {"image": "ok:1", "master_addr": "UPPER"}, {"image": "ok:1", "master_addr": "ok", "job_name": "Bad Job"}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    render_k8s_submission(plan, **( {"image": "ok:1", "master_addr": "master"} | bad ))
        with self.assertRaisesRegex(ValueError, "confirm"):
            submit_k8s(rendered)
        with self.assertRaisesRegex(ValueError, "confirm"):
            submit_k8s(rendered, confirm=False, env={"KUBECONFIG": "/tmp/kube"})
        with self.assertRaisesRegex(ValueError, "KUBECONFIG"):
            submit_k8s(rendered, confirm=True, env={})
        calls = {}

        def runner(argv, **kwargs):
            calls.update({"argv": argv, **kwargs})
            return SimpleNamespace(returncode=0, stdout="jobset.jobset.x-k8s.io/pilot-run created\n", stderr="")

        result = submit_k8s(rendered, confirm=True, env={"KUBECONFIG": "/private/kubeconfig"}, runner=runner)
        self.assertTrue(result["submitted"])
        self.assertEqual(result["job_name"], "pilot-run")
        self.assertEqual(calls["argv"], ["kubectl", "apply", "-f", "-"])
        self.assertEqual(calls["input"], manifest)
        self.assertEqual(calls["env"], {"KUBECONFIG": "/private/kubeconfig"})

        def failing(argv, **kwargs):
            return SimpleNamespace(returncode=1, stdout="", stderr="Unauthorized")

        with self.assertRaisesRegex(RuntimeError, "kubectl apply failed"):
            submit_k8s(rendered, confirm=True, env={"KUBECONFIG": "/private/kubeconfig"}, runner=failing)

        def missing_kubectl(argv, **kwargs):
            raise FileNotFoundError("kubectl")

        with self.assertRaisesRegex(ValueError, "kubectl is not installed"):
            submit_k8s(rendered, confirm=True, env={"KUBECONFIG": "/private/kubeconfig"}, runner=missing_kubectl)
