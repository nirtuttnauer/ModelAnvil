"""Frontier API: roles, project isolation, saved plans, bundles and custom runners."""
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.core.models import AuditEvent
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key

PILOT = {"model": "pilot", "training": {"tokens": 1_000_000},
         "cluster": {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "nebius"}}


@override_settings(ALLOWED_HOSTS=["testserver"])
class FrontierApiTests(TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(name="Frontier tests", slug="frontier-tests")
        self.team = Team.all_objects.create(tenant_id=self.tenant.pk, name="Team", slug="team")
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.team, name="One", slug="one")
        self.other = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.team, name="Other", slug="other")
        self.engineer = self.client_for(Role.ENGINEER, self.project, "engineer")
        self.viewer = self.client_for(Role.VIEWER, self.project, "viewer")
        self.outsider = self.client_for(Role.OWNER, self.other, "outsider")

    def client_for(self, role, project, name):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=project, name=name, role=role, secret_hash=hashed)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION="Bearer " + secret, HTTP_X_PROJECT_ID=str(project.pk))
        return client

    def test_catalog_and_readiness_need_a_session_and_show_honest_gaps(self):
        self.assertIn(APIClient().get("/api/v1/training-runs/frontier-catalog/").status_code, (401, 403))
        response = self.viewer.get("/api/v1/training-runs/frontier-catalog/")
        self.assertEqual(response.status_code, 200, response.content)
        body = response.json()
        self.assertEqual(response["Cache-Control"], "no-store")
        runtime_ids = {row["id"] for row in body["runtimes"]}
        self.assertTrue(runtime_ids >= {"nebius", "colab", "render", "custom", "slurm", "skypilot",
                                       "runpod-clusters", "together-clusters", "lambda-1cc",
                                       "aws-sagemaker-hyperpod", "gcp-vertex", "azure-ml", "fluidstack",
                                       "crusoe", "coreweave-cks", "oci-hpc", "modal", "vast", "sfcompute",
                                       "dstack", "hyperstack", "digitalocean", "ibm-cloud", "scaleway",
                                       "verda", "prime-intellect", "tensorwave", "jarvislabs", "yotta",
                                       "e2e-networks", "ovhcloud", "nscale", "baseten", "fireworks",
                                       "genesiscloud"})
        accel_ids = {row["id"] for row in body["accelerators"]}
        self.assertTrue(accel_ids >= {"h100-pcie-80", "h100-nvl-94", "h200-nvl-141", "l40-48",
                                      "rtx6000ada-48", "rtxpro6000-96", "b300-sxm-288", "gb200-nvl72-186",
                                      "gb300-nvl72-288", "mi325x-256", "mi355x-288"})
        gb200 = next(row for row in body["accelerators"] if row["id"] == "gb200-nvl72-186")
        self.assertEqual((gb200["rack_nodes"], gb200["gpus_per_node"]), (18, 4))
        self.assertIn("Dec 2026", body["pricing_note"])
        self.assertEqual([tier["tier"] for tier in body["tiers"]][:4], ["pilot", "lab", "frontier-lite", "frontier"])
        self.assertIn("mla-moe", [tier["tier"] for tier in body["tiers"]])
        self.assertTrue(all("patterns" in tier for tier in body["tiers"]))
        self.assertFalse(body["readiness"]["frontier_execution_ready"])
        self.assertIn("distributed_pretraining", body["readiness"]["blocking_gaps"])
        readiness = self.viewer.get("/api/v1/training-runs/frontier-readiness/")
        self.assertEqual(readiness.status_code, 200)
        self.assertFalse(readiness.json()["frontier_execution_ready"])

    def test_preview_requires_an_engineer_and_returns_plan_plus_bundle(self):
        self.assertEqual(self.viewer.post("/api/v1/training-runs/frontier-plan/", PILOT, format="json").status_code, 403)
        response = self.engineer.post("/api/v1/training-runs/frontier-plan/", PILOT, format="json")
        self.assertEqual(response.status_code, 200, response.content)
        body = response.json()
        self.assertTrue(body["plan"]["feasible"])
        self.assertIn("k8s-jobset.yaml", body["bundle"]["files"])
        self.assertEqual(body["bundle"]["scratch"], {"entrypoint": "pretrain.sh", "reasons": []})
        self.assertIn("--strategy fsdp2", body["bundle"]["files"]["pretrain.sh"])
        self.assertEqual(body["bundle"]["execution"]["status"], "template_only")
        no_bundle = self.engineer.post("/api/v1/training-runs/frontier-plan/", {**PILOT, "include_bundle": False}, format="json")
        self.assertEqual(no_bundle.status_code, 200)
        self.assertNotIn("bundle", no_bundle.json())
        for bad in ({**PILOT, "extra": 1}, {**PILOT, "model": "no-such-tier"},
                    {**PILOT, "cluster": {"accelerator": "h100-sxm-80", "nodes": 1, "runtime": "render"}},
                    {**PILOT, "cluster": {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "colab"}}):
            with self.subTest(bad=bad):
                result = self.engineer.post("/api/v1/training-runs/frontier-plan/", bad, format="json")
                if bad["cluster"]["runtime"] == "render":
                    self.assertEqual(result.status_code, 200)
                    self.assertFalse(result.json()["plan"]["feasible"])
                else:
                    self.assertEqual(result.status_code, 400, result.content)
        blocked = self.engineer.post("/api/v1/training-runs/frontier-plan/", {**PILOT, "cluster": {"accelerator": "h100-sxm-80", "nodes": 1, "runtime": "render"}}, format="json")
        self.assertIn("render-blueprint.yaml", blocked.json()["bundle"]["files"])
        self.assertNotIn("torchrun.sh", blocked.json()["bundle"]["files"])

    def test_saved_plan_round_trip_is_scoped_to_project_and_audited(self):
        created = self.engineer.post("/api/v1/training-runs/frontier-plans/", {**PILOT, "name": "Pilot plan"}, format="json")
        self.assertEqual(created.status_code, 201, created.content)
        body = created.json()
        plan_id = body["plan_id"]
        self.assertTrue(body["feasible"])
        self.assertEqual(body["runtime"], "nebius")
        self.assertNotIn("custom_runner", body["request"])
        import hashlib, json
        expected = hashlib.sha256(json.dumps(body["plan"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(body["plan_digest"], expected)
        self.assertTrue(AuditEvent.all_objects.filter(action="frontier.plan.create", resource_id=plan_id).exists())
        listed = self.viewer.get("/api/v1/training-runs/frontier-plans/")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual([row["plan_id"] for row in listed.json()["results"]], [plan_id])
        detail = self.viewer.get(f"/api/v1/training-runs/frontier-plans/{plan_id}/")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["plan_digest"], body["plan_digest"])
        bundle = self.viewer.get(f"/api/v1/training-runs/frontier-plans/{plan_id}/bundle/?job_name=pilot-run")
        self.assertEqual(bundle.status_code, 200, bundle.content)
        self.assertIn("k8s-jobset.yaml", bundle.json()["files"])
        self.assertEqual(self.outsider.get(f"/api/v1/training-runs/frontier-plans/{plan_id}/").status_code, 404)
        self.assertEqual(self.outsider.get(f"/api/v1/training-runs/frontier-plans/{plan_id}/bundle/").status_code, 404)
        self.assertEqual(self.outsider.get("/api/v1/training-runs/frontier-plans/").json()["results"], [])
        self.assertEqual(self.viewer.delete(f"/api/v1/training-runs/frontier-plans/{plan_id}/").status_code, 403)
        self.assertEqual(self.engineer.delete(f"/api/v1/training-runs/frontier-plans/{plan_id}/").status_code, 204)
        self.assertEqual(self.engineer.get(f"/api/v1/training-runs/frontier-plans/{plan_id}/").status_code, 404)

    def test_plan_creation_validates_name_fields_and_saves_without_a_bundle(self):
        for bad in ({**PILOT}, {**PILOT, "name": ""}, {**PILOT, "name": "x", "unknown": 1}):
            with self.subTest(bad=bad):
                self.assertEqual(self.engineer.post("/api/v1/training-runs/frontier-plans/", bad, format="json").status_code, 400)
        preview = self.engineer.post("/api/v1/training-runs/frontier-plan/", PILOT, format="json").json()
        created = self.engineer.post("/api/v1/training-runs/frontier-plans/", {**PILOT, "name": "Again"}, format="json").json()
        self.assertEqual(created["plan"], preview["plan"])
        self.assertNotIn("bundle", created)

    def test_custom_runner_crud_validation_roles_and_project_isolation(self):
        runner_input = {"name": "Owned Slurm", "kind": "slurm",
                        "command_template": "sbatch --nodes={nodes} --gpus-per-node={gpus_per_node} {bundle_dir}/slurm.sbatch",
                        "environment": {"NCCL_DEBUG": "WARN"}, "notes": "login node"}
        self.assertEqual(self.viewer.post("/api/v1/custom-runners/", runner_input, format="json").status_code, 403)
        created = self.engineer.post("/api/v1/custom-runners/", runner_input, format="json")
        self.assertEqual(created.status_code, 201, created.content)
        runner_id = created.json()["runner_id"]
        self.assertEqual(created.json()["created_by"], "engineer")
        outsider_list = self.outsider.get("/api/v1/custom-runners/").json()
        outsider_rows = outsider_list["results"] if isinstance(outsider_list, dict) else outsider_list
        self.assertEqual(outsider_rows, [])
        self.assertEqual(self.outsider.get(f"/api/v1/custom-runners/{runner_id}/").status_code, 404)
        for bad in ({**runner_input, "name": "Bad", "command_template": "sbatch {nope}"},
                    {**runner_input, "name": "Bad2", "kind": "quantum"},
                    {**runner_input, "name": "Bad3", "environment": {"lower": "x"}}):
            with self.subTest(bad=bad):
                self.assertEqual(self.engineer.post("/api/v1/custom-runners/", bad, format="json").status_code, 400)
        duplicate = self.engineer.post("/api/v1/custom-runners/", runner_input, format="json")
        self.assertEqual(duplicate.status_code, 400)
        # A runner belongs to the project that created it; another project cannot use it.
        foreign_plan = self.outsider.post("/api/v1/training-runs/frontier-plan/", {**PILOT, "runner_id": runner_id}, format="json")
        self.assertEqual(foreign_plan.status_code, 400)
        # The owning project can use the runner for a plan; runtime follows the runner kind.
        preview = self.engineer.post("/api/v1/training-runs/frontier-plan/", {**PILOT, "runner_id": runner_id,
                                     "cluster": {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8}}, format="json")
        self.assertEqual(preview.status_code, 200, preview.content)
        self.assertEqual(preview.json()["plan"]["cluster"]["runtime"]["id"], "slurm")
        files = preview.json()["bundle"]["files"]
        self.assertIn("custom-runner.sh", files)
        self.assertIn("sbatch --nodes=1 --gpus-per-node=8", files["custom-runner.sh"])
        self.assertIn("# Registered by engineer", files["custom-runner.sh"])
        self.assertIn("export NCCL_DEBUG='WARN'", files["custom-runner.sh"])
        saved = self.engineer.post("/api/v1/training-runs/frontier-plans/", {**PILOT, "name": "Owned run", "runner_id": runner_id,
                                  "cluster": {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8}}, format="json")
        self.assertEqual(saved.status_code, 201, saved.content)
        bundle = self.viewer.get(f"/api/v1/training-runs/frontier-plans/{saved.json()['plan_id']}/bundle/?job_name=owned-run")
        self.assertEqual(bundle.status_code, 200)
        self.assertIn("sbatch --nodes=1 --gpus-per-node=8", bundle.json()["files"]["custom-runner.sh"])
        patched = self.engineer.patch(f"/api/v1/custom-runners/{runner_id}/", {"notes": "changed"}, format="json")
        self.assertEqual(patched.status_code, 200, patched.content)
        self.assertEqual(patched.json()["notes"], "changed")
        self.assertEqual(self.engineer.delete(f"/api/v1/custom-runners/{runner_id}/").status_code, 204)
        self.assertEqual(self.engineer.get(f"/api/v1/custom-runners/{runner_id}/").status_code, 404)

    def test_catalog_lists_flavors_and_sizing_without_leaking_secret_values(self):
        import os
        from unittest.mock import patch
        secret = "nebius-secret-value-that-must-not-leak"
        with patch.dict(os.environ, {"NEBIUS_IAM_TOKEN": secret}):
            response = self.viewer.get("/api/v1/training-runs/frontier-catalog/")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertNotIn(secret, response.content.decode())
        self.assertIsNone(body["flavors_error"])
        self.assertIn("frontier", [tier["tier"] for tier in body["tiers"]])
        self.assertEqual(body["sizing"]["min_parameters"], 10_000_000)
        self.assertEqual(body["sizing"]["max_parameters"], 5_000_000_000_000)
        self.assertEqual(body["sizing"]["kinds"], ["dense", "moe"])
        nebius = next(row for row in body["flavors"] if row["id"] == "nebius-pilot-h100")
        self.assertEqual(nebius["secrets_ready"], {"NEBIUS_IAM_TOKEN": True, "NEBIUS_PROJECT_ID": False})
        self.assertEqual(nebius["tier"], "pilot")
        flavor_ids = {row["id"] for row in body["flavors"]}
        self.assertTrue(flavor_ids >= {"skypilot-aws-pilot", "runpod-clusters-lab", "together-lab-h200",
                                       "coreweave-gb200-frontier-lite", "aws-hyperpod-lab",
                                       "gcp-vertex-lab", "azure-ml-lab"})

    def test_sizing_endpoint_spans_slm_to_frontier_and_feeds_the_planner(self):
        self.assertEqual(self.viewer.post("/api/v1/training-runs/frontier-size-model/", {"target_parameters": 7_000_000_000}, format="json").status_code, 403)
        for target, kind, extra in ((135_000_000, "dense", {}), (7_000_000_000, "dense", {}), (1_000_000_000_000, "moe", {}),
                                    (30_000_000_000, "moe", {"attention": "mla"}),
                                    (80_000_000_000, "moe", {"linear_attention_fraction": 0.75, "linear_kind": "mamba2"}),
                                    (100_000_000_000, "moe", {"moe_layer_frequency": 2, "local_attention_fraction": 0.5, "sliding_window": 4096})):
            with self.subTest(target=target, kind=kind, extra=extra):
                response = self.engineer.post("/api/v1/training-runs/frontier-size-model/",
                                              {"target_parameters": target, "kind": kind, **extra}, format="json")
                self.assertEqual(response.status_code, 200, response.content)
                body = response.json()
                self.assertLess(body["relative_error"], 0.02)
                self.assertEqual(body["schema_version"], "modelanvil.frontier-sized-model.v1")
                self.assertIn("patterns", body)
                layers = body["spec"]["layers"]
                if "linear_attention_fraction" in extra:
                    self.assertEqual(body["spec"]["linear_kind"], "mamba2")
                    self.assertEqual(body["spec"]["linear_attention_layers"], round(layers * extra["linear_attention_fraction"]))
                if "moe_layer_frequency" in extra:
                    self.assertEqual(body["spec"]["moe_layer_frequency"], 2)
                    self.assertEqual(body["spec"]["sliding_window"], 4096)
                    self.assertEqual(body["spec"]["local_attention_layers"], round(layers * extra["local_attention_fraction"]))
                    self.assertIn("interleaved-moe", body["patterns"])
        mla = self.engineer.post("/api/v1/training-runs/frontier-size-model/",
                                 {"target_parameters": 30_000_000_000, "kind": "moe", "attention": "mla"}, format="json").json()
        self.assertIn("mla", mla["patterns"])
        preview = self.engineer.post("/api/v1/training-runs/frontier-plan/", {"model": "mla-moe",
                                     "cluster": {"accelerator": "h200-sxm-141", "nodes": 64, "gpus_per_node": 8, "runtime": "nebius"},
                                     "include_bundle": False}, format="json")
        self.assertEqual(preview.status_code, 200, preview.content)
        self.assertTrue(preview.json()["plan"]["feasible"])
        self.assertEqual(preview.json()["plan"]["model"]["spec"]["attention"], "mla")
        sized = self.engineer.post("/api/v1/training-runs/frontier-size-model/", {"target_parameters": 7_000_000_000}, format="json").json()
        preview = self.engineer.post("/api/v1/training-runs/frontier-plan/", {"model": sized["spec"], "cluster": PILOT["cluster"]}, format="json")
        self.assertEqual(preview.status_code, 200, preview.content)
        self.assertEqual(preview.json()["plan"]["model"]["name"], sized["spec"]["name"])
        preview = self.engineer.post("/api/v1/training-runs/frontier-plan/", {"model": {"target_parameters": 135_000_000},
                                                                       "cluster": PILOT["cluster"]}, format="json")
        self.assertEqual(preview.status_code, 200, preview.content)
        self.assertLess(preview.json()["plan"]["model"]["breakdown"]["total"], 200_000_000)
        for bad in ({}, {"target_parameters": 5}, {"target_parameters": 7_000_000_000, "unknown": 1},
                    {"target_parameters": 7_000_000_000, "kind": "sparse"}):
            self.assertEqual(self.engineer.post("/api/v1/training-runs/frontier-size-model/", bad, format="json").status_code, 400)

    def test_preview_accepts_flavors_and_explicit_fields_override_them(self):
        preview = self.engineer.post("/api/v1/training-runs/frontier-plan/", {"flavor": "nebius-pilot-h100", "include_bundle": False}, format="json")
        self.assertEqual(preview.status_code, 200, preview.content)
        plan = preview.json()["plan"]
        self.assertTrue(plan["feasible"])
        self.assertEqual(plan["cluster"]["runtime"]["id"], "nebius")
        self.assertEqual(plan["cluster"]["total_gpus"], 8)
        self.assertEqual(plan["model"]["name"], "pilot")
        self.assertEqual(plan["training"]["tokens"], 40_000_000_000)
        overridden = self.engineer.post("/api/v1/training-runs/frontier-plan/", {
            "flavor": "nebius-frontier-h200", "cluster": {"nodes": 32}, "training": {"mfu": 0.4},
            "model": {"target_parameters": 500_000_000_000, "kind": "moe"}, "include_bundle": False}, format="json")
        self.assertEqual(overridden.status_code, 200, overridden.content)
        over = overridden.json()["plan"]
        self.assertEqual(over["cluster"]["total_gpus"], 256)
        self.assertEqual(over["cluster"]["accelerator"]["id"], "h200-sxm-141")
        self.assertEqual(over["training"]["mfu"], 0.4)
        self.assertLess(over["model"]["breakdown"]["total"], 600_000_000_000)
        self.assertEqual(self.engineer.post("/api/v1/training-runs/frontier-plan/", {"flavor": "no-such-flavor"}, format="json").status_code, 400)
        saved = self.engineer.post("/api/v1/training-runs/frontier-plans/", {"name": "Flavored plan", "flavor": "nebius-lab-h200", "cluster": {"nodes": 4}}, format="json")
        self.assertEqual(saved.status_code, 201, saved.content)
        self.assertEqual(saved.json()["request"]["flavor"], "nebius-lab-h200")
        self.assertTrue(saved.json()["feasible"])

    def test_preview_new_flavors_export_runtime_specific_templates(self):
        cases = {
            "skypilot-aws-pilot": ("skypilot", "skypilot.yaml"),
            "runpod-clusters-lab": ("runpod-clusters", "runpod-clusters.json"),
            "together-lab-h200": ("together-clusters", "together-clusters.json"),
            "coreweave-gb200-frontier-lite": ("coreweave-cks", "k8s-jobset.yaml"),
            "aws-hyperpod-lab": ("aws-sagemaker-hyperpod", "sagemaker-hyperpod.json"),
            "gcp-vertex-lab": ("gcp-vertex", "vertex-customjob.json"),
            "azure-ml-lab": ("azure-ml", "azure-ml-job.yaml"),
        }
        for flavor, (runtime_id, filename) in cases.items():
            with self.subTest(flavor=flavor):
                response = self.engineer.post("/api/v1/training-runs/frontier-plan/",
                                              {"flavor": flavor, "job_name": "api-check"}, format="json")
                self.assertEqual(response.status_code, 200, response.content)
                body = response.json()
                self.assertTrue(body["plan"]["feasible"], body["plan"]["advice"])
                self.assertEqual(body["plan"]["cluster"]["runtime"]["id"], runtime_id)
                self.assertIn(filename, body["bundle"]["files"])
                self.assertIn("TEMPLATE ONLY", body["bundle"]["files"][filename])
                self.assertIn("TEMPLATE ONLY", body["bundle"]["files"]["README.md"])
        runpod = self.engineer.post("/api/v1/training-runs/frontier-plan/", {"flavor": "runpod-clusters-lab"}, format="json").json()
        self.assertEqual(runpod["plan"]["cluster"]["total_gpus"], 16)
        import json as _json
        self.assertEqual(_json.loads(runpod["bundle"]["files"]["runpod-clusters.json"])["type"], "TRAINING")
        coreweave = self.engineer.post("/api/v1/training-runs/frontier-plan/", {"flavor": "coreweave-gb200-frontier-lite"}, format="json").json()
        self.assertEqual(coreweave["plan"]["cluster"]["total_gpus"], 72)
        self.assertEqual(coreweave["plan"]["cluster"]["rack_nodes"], 18)
        self.assertEqual(coreweave["plan"]["cluster"]["nvlink_domains"], 1)
        self.assertFalse(any("partial NVL72" in warning for warning in coreweave["plan"]["warnings"]))

    def test_capacity_endpoint_suggests_largest_models_from_clusters_and_flavors(self):
        body = {"clusters": [PILOT["cluster"], {"accelerator": "a100-sxm-40", "nodes": 1, "gpus_per_node": 8, "runtime": "kubernetes"}],
                "constraints": {"max_wall_days": 30}}
        self.assertEqual(self.viewer.post("/api/v1/training-runs/frontier-capacity/", body, format="json").status_code, 403)
        response = self.engineer.post("/api/v1/training-runs/frontier-capacity/", body, format="json")
        self.assertEqual(response.status_code, 200, response.content)
        advice = response.json()
        self.assertEqual(advice["schema_version"], "modelanvil.frontier-capacity.v1")
        self.assertEqual(len(advice["clusters"]), 2)
        self.assertIsNotNone(advice["recommendation"])
        self.assertIn(advice["recommendation"]["limited_by"], ("wall_time", "memory", "cost"))
        self.assertEqual(advice["recommendation"]["cluster_index"], 0)
        self.assertFalse(advice["execution"]["frontier_execution_ready"])
        flavored = self.engineer.post("/api/v1/training-runs/frontier-capacity/", {"flavors": ["nebius-pilot-h100", "runpod-pilot-h100"],
                                                                     "constraints": {"max_wall_days": 14}}, format="json")
        self.assertEqual(flavored.status_code, 200, flavored.content)
        rows = flavored.json()["clusters"]
        self.assertEqual([row["runtime"] for row in rows], ["nebius", "runpod"])
        self.assertIn("Nebius pilot", rows[0]["label"])
        self.assertEqual(rows[0]["world_size"], 8)
        for bad in ({}, {"clusters": [{"accelerator": "h100-sxm-80", "nodes": 1, "runtime": "render"}]},
                    {"flavors": ["nope"]}, {"clusters": [PILOT["cluster"]], "constraints": {"bogus": 1}},
                    {"clusters": [PILOT["cluster"]], "other": 1}):
            with self.subTest(bad=bad):
                self.assertEqual(self.engineer.post("/api/v1/training-runs/frontier-capacity/", bad, format="json").status_code, 400)

    def test_custom_runner_secrets_are_named_never_stored_or_bundled(self):
        inline = {"name": "Secret cluster", "kind": "ssh", "command_template": "ssh gpu 'cd {bundle_dir} && ./run.sh'",
                  "environment": {"NCCL_DEBUG": "WARN"}, "secret_env": ["MY_CLUSTER_TOKEN"]}
        base = {"model": "pilot", "training": {"tokens": 1_000_000},
                "cluster": {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8}}
        import os
        from unittest.mock import patch
        secret = "token-value-never-in-bundle"
        with patch.dict(os.environ, {"MY_CLUSTER_TOKEN": secret}):
            response = self.engineer.post("/api/v1/training-runs/frontier-plan/", {**base, "custom_runner": inline}, format="json")
        self.assertEqual(response.status_code, 200, response.content)
        self.assertNotIn(secret, response.content.decode())
        script = response.json()["bundle"]["files"]["custom-runner.sh"]
        self.assertIn('MY_CLUSTER_TOKEN:?Set MY_CLUSTER_TOKEN', script)
        self.assertNotIn(secret, script)
        self.assertIn("# Registered by engineer", script)
        self.assertIn("export NCCL_DEBUG='WARN'", script)
        saved = self.engineer.post("/api/v1/training-runs/frontier-plans/", {**base, "name": "Secret plan", "custom_runner": inline}, format="json")
        self.assertEqual(saved.status_code, 201, saved.content)
        self.assertEqual(saved.json()["request"]["custom_runner"]["secret_env"], ["MY_CLUSTER_TOKEN"])
        self.assertNotIn(secret, saved.content.decode())
        stored = self.engineer.post("/api/v1/custom-runners/", {**inline, "secret_env": ["MY_CLUSTER_TOKEN"]}, format="json")
        self.assertEqual(stored.status_code, 201, stored.content)
        self.assertEqual(stored.json()["secret_env"], ["MY_CLUSTER_TOKEN"])
        for bad in ({**inline, "name": "Literal secret", "environment": {"MY_CLUSTER_TOKEN": "abc"}},
                    {**inline, "name": "Overlap", "secret_env": ["NCCL_DEBUG"]},
                    {**inline, "name": "Bad name", "secret_env": ["not-valid"]},
                    {**inline, "name": "Too many", "secret_env": [f"VAR_{i}" for i in range(17)]}):
            with self.subTest(bad=bad["name"]):
                self.assertEqual(self.engineer.post("/api/v1/custom-runners/", bad, format="json").status_code, 400)

    def test_inline_custom_runner_is_validated_and_not_stored(self):
        inline = {"name": "SSH cluster", "kind": "ssh", "command_template": "ssh gpu 'cd {bundle_dir} && ./run.sh'", "environment": {}}
        base = {"model": "pilot", "training": {"tokens": 1_000_000},
                "cluster": {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8}}
        response = self.engineer.post("/api/v1/training-runs/frontier-plan/", {**base, "custom_runner": inline}, format="json")
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(response.json()["plan"]["cluster"]["runtime"]["id"], "custom")
        self.assertIn("custom-runner.sh", response.json()["bundle"]["files"])
        self.assertEqual(self.engineer.post("/api/v1/training-runs/frontier-plan/", {**PILOT, "custom_runner": inline}, format="json").status_code, 400)
        saved = self.engineer.post("/api/v1/training-runs/frontier-plans/", {**base, "name": "Inline", "custom_runner": inline}, format="json")
        self.assertEqual(saved.status_code, 201)
        self.assertEqual(ApiKey.objects.filter(name="engineer").count(), 1)
        bad = self.engineer.post("/api/v1/training-runs/frontier-plan/", {**base, "custom_runner": {**inline, "command_template": "{evil}"}}, format="json")
        self.assertEqual(bad.status_code, 400)
        missing = self.engineer.post("/api/v1/training-runs/frontier-plan/",
                                     {**base, "cluster": {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "custom"}},
                                     format="json")
        self.assertEqual(missing.status_code, 400)
