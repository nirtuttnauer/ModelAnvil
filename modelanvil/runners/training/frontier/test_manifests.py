"""Launch bundle templates and custom runner validation."""
import json
import os
from unittest.mock import patch

from django.test import SimpleTestCase

from modelanvil.runners.training.frontier.catalog import RUNTIMES
from modelanvil.runners.training.frontier.custom_runner import render_runner_command, validate_runner_input
from modelanvil.runners.training.frontier.manifests import (
    JOB_FILES,
    colab_notebook,
    custom_runner_script,
    k8s_jobset,
    launch_bundle,
    render_blueprint,
    runpod_pod,
    slurm_script,
    torchrun_script,
)
from modelanvil.runners.training.frontier.planner import plan_training


def plan(tier="pilot", accelerator="h200-sxm-141", nodes=1, gpus=8, runtime="kubernetes", **training):
    return plan_training(tier, {"tokens": 1_000_000, **training},
                         {"accelerator": accelerator, "nodes": nodes, "gpus_per_node": gpus, "runtime": runtime})


RUNNER = validate_runner_input(
    name="owned slurm", kind="slurm",
    command_template="ssh login 'sbatch --nodes={nodes} --gpus-per-node={gpus_per_node} {bundle_dir}/job.sh' # {job_name} {world_size}",
    environment={"NCCL_DEBUG": "WARN"},
)


class BundleTests(SimpleTestCase):
    def test_nebius_bundle_exports_a_kubernetes_jobset_configmap_and_templates(self):
        bundle = launch_bundle(plan(runtime="nebius"), job_name="pilot-run")
        self.assertEqual(bundle["schema_version"], "modelanvil.frontier-bundle.v1")
        self.assertEqual(bundle["execution"]["status"], "template_only")
        self.assertFalse(bundle["execution"]["executable"])
        files = bundle["files"]
        for name in ("frontier-plan.json", "model-config.json", "torchrun.sh", "k8s-jobset.yaml", "render-blueprint.yaml", "README.md"):
            self.assertIn(name, files)
        self.assertNotIn("slurm.sbatch", files)
        text = files["k8s-jobset.yaml"]
        self.assertIn("TEMPLATE ONLY", text)
        self.assertIn("kind: JobSet", text)
        self.assertIn("kind: ConfigMap", text)
        self.assertIn("apiVersion: jobset.x-k8s.io/v1alpha2", text)
        self.assertIn("replicas: 1", text)
        self.assertIn('nvidia.com/gpu: "8"', text)
        self.assertIn("FRONTIER_TRAIN_CMD", text)
        self.assertIn("MASTER_ADDR", text)
        self.assertIn("model-config.json", text)
        self.assertEqual(json.loads(files["frontier-plan.json"])["schema_version"], "modelanvil.frontier-plan.v1")
        self.assertEqual(json.loads(files["model-config.json"])["architecture"], "decoder_only_transformer")
        self.assertIn("TEMPLATE ONLY", files["torchrun.sh"])
        self.assertIn("TEMPLATE ONLY", files["README.md"])
        self.assertIn("distributed_pretraining", files["README.md"])

    def test_slurm_bundle_has_nodes_gpus_srun_and_a_matching_torchrun_step(self):
        bundle = launch_bundle(plan(tier="lab", nodes=4, gpus=8, runtime="slurm"), job_name="lab-70b")
        text = bundle["files"]["slurm.sbatch"]
        self.assertIn("#SBATCH --nodes=4", text)
        self.assertIn("#SBATCH --gpus-per-node=8", text)
        self.assertIn("srun --nodes=4 --ntasks=4", text)
        self.assertIn("torchrun --nnodes=4 --nproc_per_node=8", text)
        self.assertIn("TEMPLATE ONLY", text)
        self.assertIn("FRONTIER_TRAIN_CMD", text)
        self.assertNotIn("k8s-jobset.yaml", bundle["files"])

    def test_colab_and_runpod_are_exported_as_pilot_templates_only(self):
        colab_plan = plan(accelerator="a100-sxm-40", nodes=1, gpus=1, runtime="colab")
        notebook = json.loads(colab_notebook(colab_plan, "pilot-colab"))
        self.assertEqual(notebook["nbformat"], 4)
        source = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
        self.assertIn("TEMPLATE ONLY", source)
        self.assertIn("frontier plan cannot run", source)
        self.assertIn("FRONTIER_TRAIN_CMD", source)
        code_source = "".join(notebook["cells"][1]["source"])
        self.assertIn("\nimport json", code_source)
        self.assertTrue(code_source.endswith("\n"))
        compile(code_source, "colab.ipynb", "exec")
        bundle = launch_bundle(colab_plan, job_name="pilot-colab")
        self.assertIn("colab.ipynb", bundle["files"])
        pod = json.loads(runpod_pod(plan(accelerator="h100-sxm-80", runtime="runpod"), "pilot-pod"))
        self.assertTrue(pod["template_only"])
        self.assertEqual(pod["create_pod"]["gpu"], {"id": "h100-sxm-80", "count": 8})
        self.assertIn("single node", " ".join(pod["notes"]))

    def test_render_is_exported_as_a_control_plane_blueprint_not_a_gpu_job(self):
        blocked = plan(runtime="render")
        self.assertFalse(blocked["feasible"])
        bundle = launch_bundle(blocked)
        self.assertNotIn("torchrun.sh", bundle["files"])
        self.assertNotIn("k8s-jobset.yaml", bundle["files"])
        blueprint = bundle["files"]["render-blueprint.yaml"]
        self.assertIn("deploy/production/Dockerfile", blueprint)
        self.assertIn("type: web", blueprint)
        self.assertIn("databases:", blueprint)
        self.assertIn("Render does not provide GPU training runtimes", blueprint)
        self.assertIn("TEMPLATE ONLY", blueprint)
        self.assertEqual(blueprint, render_blueprint())

    def test_custom_runtime_needs_a_runner_and_renders_the_owned_cluster_command(self):
        custom = plan(runtime="custom")
        with self.assertRaisesRegex(ValueError, "custom runner"):
            launch_bundle(custom)
        bundle = launch_bundle(custom, job_name="owned-run", custom_runner=RUNNER)
        script = bundle["files"]["custom-runner.sh"]
        self.assertIn("TEMPLATE ONLY", script)
        self.assertIn("export NCCL_DEBUG='WARN'", script)
        self.assertIn("--nodes=1 --gpus-per-node=8", script)
        self.assertIn("# owned-run 8", script)
        self.assertIn("export FRONTIER_WORLD_SIZE=8", script)
        self.assertNotIn("k8s-jobset.yaml", bundle["files"])
        self.assertNotIn("slurm.sbatch", bundle["files"])

    def test_custom_runner_validation_refuses_unknown_placeholders_and_bad_values(self):
        good = validate_runner_input(name="mine", kind="ssh", command_template="cd {bundle_dir} && ./run.sh {nodes}",
                                     environment={"A_B": "1"}, notes="owned")
        self.assertEqual(good["placeholders"], ["bundle_dir", "nodes"])
        bad_templates = ["{nope}", "{nodes!r}", "{nodes:03d}", "{nodes", "x" * 4001, "", "echo \x00"]
        for template in bad_templates:
            with self.subTest(template=template[:20]):
                with self.assertRaises(ValueError):
                    validate_runner_input(name="mine", kind="ssh", command_template=template)
        with self.assertRaises(ValueError):
            validate_runner_input(name="", kind="ssh", command_template="x")
        with self.assertRaises(ValueError):
            validate_runner_input(name="mine", kind="quantum", command_template="x")
        with self.assertRaises(ValueError):
            validate_runner_input(name="mine", kind="ssh", command_template="x", environment={"bad-key": "1"})
        with self.assertRaises(ValueError):
            validate_runner_input(name="mine", kind="ssh", command_template="x", environment={"A": 1})

    def test_render_command_refuses_a_bad_job_name_and_uses_only_plan_numbers(self):
        rendered = render_runner_command(RUNNER, plan(runtime="custom"), job_name="my-run")
        self.assertIn("my-run", rendered)
        with self.assertRaises(ValueError):
            render_runner_command(RUNNER, plan(runtime="custom"), job_name="Bad Name; rm -rf /")
        with self.assertRaises(ValueError):
            launch_bundle(plan(runtime="slurm"), job_name="UPPER CASE")

    def test_custom_runner_script_requires_a_feasible_plan(self):
        blocked = plan(runtime="render")
        with self.assertRaises(ValueError):
            custom_runner_script(blocked, "x", RUNNER)

    def test_every_trainable_runtime_produces_a_template_only_bundle(self):
        for runtime_id, runtime in RUNTIMES.items():
            if not runtime["can_train"]:
                continue
            with self.subTest(runtime=runtime_id):
                accelerator = runtime["gpu_classes"][0]
                p = plan_training("pilot", {"tokens": 1_000_000},
                                  {"accelerator": accelerator, "nodes": 1, "runtime": runtime_id})
                runner = RUNNER if runtime["kind"] == "custom" else None
                bundle = launch_bundle(p, job_name="check-run", custom_runner=runner)
                filename = JOB_FILES[runtime["kind"]]
                self.assertIn(filename, bundle["files"])
                text = bundle["files"][filename]
                self.assertIn("TEMPLATE ONLY", text)
                if filename.endswith(".json"):
                    json.loads(text)
                if runtime["kind"] == "custom":
                    self.assertEqual(filename, "custom-runner.sh")
                    with self.assertRaisesRegex(ValueError, "custom runner"):
                        launch_bundle(p, job_name="check-run")
        self.assertFalse(RUNTIMES["render"]["can_train"])
        custom_runtime = next(rid for rid, row in RUNTIMES.items()
                              if row["can_train"] and row["kind"] == "custom" and rid != "custom")
        p = plan_training("pilot", {"tokens": 1_000_000},
                          {"accelerator": RUNTIMES[custom_runtime]["gpu_classes"][0], "nodes": 1,
                           "runtime": custom_runtime})
        with self.assertRaisesRegex(ValueError, "custom runner"):
            launch_bundle(p, job_name="check-run")

    def test_skypilot_yaml_maps_accelerators_and_runs_torchrun(self):
        p = plan(runtime="skypilot", accelerator="h100-sxm-80", nodes=2, gpus=8)
        bundle = launch_bundle(p, job_name="sky-run")
        text = bundle["files"]["skypilot.yaml"]
        self.assertIn("TEMPLATE ONLY", text)
        self.assertIn('accelerators: "H100:8"', text)
        self.assertIn("nodes: 2", text)
        self.assertIn("workdir: .", text)
        self.assertIn("docker:REPLACE_WITH_TRAINER_IMAGE", text)
        self.assertIn("FRONTIER_TRAIN_CMD", text)
        self.assertIn("torchrun --nnodes=2 --nproc_per_node=8", text)
        self.assertIn("SKYPILOT_NODE_RANK", text)
        fallback = plan(runtime="skypilot", accelerator="h100-nvl-94", nodes=1, gpus=8)
        self.assertIn('accelerators: "H100-NVL:8"', launch_bundle(fallback)["files"]["skypilot.yaml"])

    def test_runpod_clusters_and_together_json_templates(self):
        p = plan(runtime="runpod-clusters", accelerator="h200-sxm-141", nodes=2, gpus=8)
        bundle = launch_bundle(p, job_name="rp-run")
        doc = json.loads(bundle["files"]["runpod-clusters.json"])
        self.assertTrue(doc["template_only"])
        self.assertEqual(doc["method"], "POST")
        self.assertIn("https://api.runpod.io/v2/clusters", doc["url"])
        self.assertEqual(doc["name"], "rp-run")
        self.assertEqual(doc["type"], "TRAINING")
        self.assertEqual(doc["compute"], {"gpuTypeId": "h200-sxm-141", "gpuCountPerPod": 8,
                                          "podCount": 2, "dataCenterIds": ["REPLACE_ME"]})
        self.assertEqual(doc["imageName"], "REPLACE_ME")
        self.assertEqual(doc["env"]["FRONTIER_TRAIN_CMD"], "REPLACE_ME")
        self.assertIn("TEMPLATE ONLY", " ".join(doc["notes"]))
        self.assertIn("RUNPOD_API_KEY", " ".join(doc["notes"]))

        together = plan(runtime="together-clusters", accelerator="h200-sxm-141", nodes=2, gpus=8)
        bundle = launch_bundle(together, job_name="tg-run")
        doc = json.loads(bundle["files"]["together-clusters.json"])
        self.assertTrue(doc["template_only"])
        self.assertEqual(doc["cluster_name"], "tg-run")
        self.assertEqual(doc["gpu_type"], "H200_SXM")
        self.assertEqual(doc["num_gpus"], 16)
        self.assertEqual(doc["cluster_type"], "KUBERNETES")
        self.assertEqual(doc["region"], "REPLACE_ME")
        self.assertEqual(doc["billing_type"], "REPLACE_ME")
        self.assertIn("REPLACE", json.dumps(doc["volume"]))
        self.assertIn("TEMPLATE ONLY", " ".join(doc["notes"]))
        gb = plan(runtime="together-clusters", accelerator="gb200-nvl72-186", nodes=18, gpus=4)
        gb_doc = json.loads(launch_bundle(gb)["files"]["together-clusters.json"])
        self.assertEqual(gb_doc["gpu_type"], "GB200_NVL")
        self.assertEqual(gb_doc["num_gpus"], 72)

    def test_vendor_json_templates_parse_and_carry_placeholders(self):
        cases = {
            "aws-sagemaker-hyperpod": ("h200-sxm-141", "ml.p5e.48xlarge"),
            "gcp-vertex": ("h200-sxm-141", "NVIDIA_H200_141GB"),
            "fluidstack": ("h100-sxm-80", "h100"),
            "crusoe": ("h100-sxm-80", "h100-80gb-sxm-ib.8x"),
            "vast": ("h100-sxm-80", "ssh_direct"),
            "sfcompute": ("h100-sxm-80", "H100_SXM5_80GB"),
        }
        documents = {}
        for runtime_id, (accelerator, mapped) in cases.items():
            with self.subTest(runtime=runtime_id):
                p = plan(runtime=runtime_id, accelerator=accelerator, nodes=1, gpus=8)
                bundle = launch_bundle(p, job_name="vendor-run", custom_runner=RUNNER if RUNTIMES[runtime_id]["kind"] == "custom" else None)
                filename = JOB_FILES[RUNTIMES[runtime_id]["kind"]]
                text = bundle["files"][filename]
                self.assertIn("TEMPLATE ONLY", text)
                doc = json.loads(text)
                self.assertTrue(doc["template_only"])
                self.assertIn("TEMPLATE ONLY", " ".join(doc["notes"]))
                documents[runtime_id] = (doc, mapped)
        sagemaker, mapped = documents["aws-sagemaker-hyperpod"]
        self.assertEqual(sagemaker["InstanceGroups"][0]["InstanceType"], mapped)
        self.assertEqual(sagemaker["InstanceGroups"][0]["InstanceCount"], 1)
        self.assertIn("REPLACE", sagemaker["InstanceGroups"][0]["ExecutionRole"])
        self.assertIn("Eks", sagemaker["Orchestrator"])
        self.assertIn("REPLACE", sagemaker["VpcConfig"]["SecurityGroupIds"][0])
        self.assertIn("Slurm", " ".join(sagemaker["notes"]))
        self.assertIn("SubnetIds", " ".join(sagemaker["notes"]))

        vertex, mapped = documents["gcp-vertex"]
        self.assertEqual(vertex["displayName"], "vendor-run")
        pool = vertex["jobSpec"]["workerPoolSpecs"][0]
        self.assertEqual(pool["machineSpec"]["acceleratorType"], mapped)
        self.assertEqual(pool["machineSpec"]["acceleratorCount"], 8)
        self.assertEqual(pool["replicaCount"], 1)
        self.assertIn("REPLACE", pool["containerSpec"]["imageUri"])
        self.assertIn("REPLACE", pool["containerSpec"]["args"][0])
        self.assertEqual(vertex["jobSpec"]["scheduling"]["strategy"], "FLEX_START")
        self.assertIn("REPLACE", vertex["jobSpec"]["serviceAccount"])
        self.assertIn("7-day", " ".join(vertex["notes"]))

        fluidstack, mapped = documents["fluidstack"]
        self.assertEqual(fluidstack["cluster_type"], "kubernetes")
        self.assertEqual(fluidstack["region"], "REPLACE_ME")
        self.assertEqual(fluidstack["node_pool"]["gpu_type"], mapped)
        self.assertEqual(fluidstack["node_pool"]["node_count"], 1)
        self.assertEqual(fluidstack["node_pool"]["image"], "REPLACE_WITH_TRAINER_IMAGE")
        self.assertTrue(fluidstack["ssh_keys"])

        crusoe, mapped = documents["crusoe"]
        self.assertEqual(crusoe["cluster_type"], "KUBERNETES")
        self.assertEqual(crusoe["location"], "REPLACE_ME")
        self.assertEqual(crusoe["node_set"]["node_type"], mapped)
        self.assertEqual(crusoe["node_set"]["node_count"], 1)
        self.assertIn("REPLACE", crusoe["node_set"]["ib_partition_id"])

        vast, mapped = documents["vast"]
        self.assertEqual(vast["method"], "PUT")
        self.assertIn("/api/v0/asks/", vast["url"])
        self.assertEqual(vast["image"], "REPLACE_WITH_TRAINER_IMAGE")
        self.assertEqual(vast["runtype"], mapped)
        self.assertEqual(vast["label"], "vendor-run")
        self.assertIn("FRONTIER_TRAIN_CMD", vast["env"])
        self.assertIn("REPLACE", vast["onstart"])
        self.assertIn("single-node", " ".join(vast["notes"]))

        sf, mapped = documents["sfcompute"]
        self.assertEqual(sf["node_type"], mapped)
        self.assertEqual(sf["desired_count"], 1)
        self.assertIn("REPLACE", sf["pool"])
        self.assertIn("REPLACE", sf["start_at"])
        self.assertIn("REPLACE", sf["end_at"])
        self.assertIn("REPLACE", sf["max_price_per_node_hour"])

    def test_yaml_and_python_vendor_manifests_are_marked_templates(self):
        azure = plan(runtime="azure-ml", accelerator="h200-sxm-141", nodes=2, gpus=8)
        text = launch_bundle(azure)["files"]["azure-ml-job.yaml"]
        for marker in ("TEMPLATE ONLY", "type: command", "experiment_name:", "command: |",
                       "FRONTIER_TRAIN_CMD", "environment:", "REPLACE_WITH_TRAINER_IMAGE",
                       "compute:", "instance_count:", "instance_type: REPLACE_WITH_INSTANCE_TYPE",
                       "identity:", "torchrun"):
            self.assertIn(marker, text)

        dstack = plan(runtime="dstack", accelerator="h100-sxm-80", nodes=2, gpus=8)
        text = launch_bundle(dstack)["files"]["dstack-task.yaml"]
        for marker in ("TEMPLATE ONLY", "type: task", "nodes: 2", "backends:", "resources:",
                       'gpu: "H100:8"', "image: REPLACE_WITH_TRAINER_IMAGE", "FRONTIER_TRAIN_CMD",
                       "torchrun --nnodes=2 --nproc_per_node=8"):
            self.assertIn(marker, text)

        modal = plan(runtime="modal", accelerator="h100-sxm-80", nodes=2, gpus=8)
        text = launch_bundle(modal)["files"]["modal_app.py"]
        for marker in ("TEMPLATE ONLY", "modal.App", "@app.function(gpu=\"H100:8\"",
                       "@modal.clustered(size=2, rdma=True)", "REPLACE_WITH_TRAINER_IMAGE",
                       "FRONTIER_TRAIN_CMD", "torchrun", "version-sensitive"):
            self.assertIn(marker, text)

    def test_generated_templates_guard_against_placeholder_values(self):
        nebius = launch_bundle(plan(runtime="nebius"))["files"]
        for name in ("torchrun.sh", "k8s-jobset.yaml"):
            with self.subTest(file=name):
                text = nebius[name]
                self.assertIn('"${FRONTIER_TRAIN_CMD}" = "REPLACE_ME"', text)
                self.assertIn('"${MASTER_ADDR}" = "REPLACE_ME"', text)
        k8s = nebius["k8s-jobset.yaml"]
        self.assertIn("--rdzv_id=frontier-run", k8s)
        self.assertNotIn("hostname | sed", k8s)
        for runtime_id, filename in (("slurm", "slurm.sbatch"), ("skypilot", "skypilot.yaml"),
                                     ("azure-ml", "azure-ml-job.yaml"), ("dstack", "dstack-task.yaml")):
            with self.subTest(runtime=runtime_id):
                text = launch_bundle(plan(runtime=runtime_id))["files"][filename]
                self.assertIn('"${FRONTIER_TRAIN_CMD}" = "REPLACE_ME"', text)
                self.assertIn('"${MASTER_ADDR}" = "REPLACE_ME"', text)
        modal = launch_bundle(plan(runtime="modal"))["files"]["modal_app.py"]
        self.assertIn('assert "REPLACE_WITH_" not in IMAGE', modal)
        self.assertIn('assert cmd and cmd != "REPLACE_ME"', modal)
        self.assertIn('assert master_addr != "REPLACE_ME"', modal)

    def test_bundle_never_embeds_secret_values(self):
        secret = "super-secret-value-must-not-leak"
        p = plan(runtime="runpod-clusters", accelerator="h200-sxm-141", nodes=2, gpus=8)
        with patch.dict(os.environ, {"RUNPOD_API_KEY": secret, "TOGETHER_API_KEY": secret}):
            bundle = launch_bundle(p, job_name="secret-check")
        text = "\n".join(bundle["files"].values())
        self.assertNotIn(secret, text)
        self.assertIn("TEMPLATE ONLY", bundle["files"]["runpod-clusters.json"])


class DirectTemplateTests(SimpleTestCase):
    def test_template_markers_and_required_values(self):
        p = plan(runtime="slurm")
        self.assertIn("TEMPLATE ONLY", torchrun_script(p, "run"))
        self.assertIn("TEMPLATE ONLY", slurm_script(p, "run"))
        self.assertIn("TEMPLATE ONLY", k8s_jobset(p, "run"))
        self.assertIn("TEMPLATE ONLY", colab_notebook(p, "run"))
