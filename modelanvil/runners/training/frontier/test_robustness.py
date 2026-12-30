"""Regression tests from the frontier layer review: loud validation, no 500s, replayable plans."""
import math
from unittest.mock import patch

from django.db import IntegrityError, transaction
from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners.training.frontier.capacity import suggest_capacity
from modelanvil.runners.training.frontier.planner import plan_training
from modelanvil.runners.training.frontier.sizing import size_model
from modelanvil.runners.training.frontier.spec import spec_from_dict

BASE = dict(layers=4, hidden=256, heads=4, kv_heads=2, head_dim=64, intermediate=512, vocab=1000, context=1024)
MLA = dict(layers=4, hidden=512, heads=8, kv_heads=0, head_dim=0, intermediate=1024, vocab=1024, context=4096,
           attention="mla", mla_kv_lora_rank=128, mla_qk_nope_head_dim=128, mla_qk_rope_head_dim=64, mla_v_head_dim=128)
H100 = {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "kubernetes"}


class LoudValidationTests(SimpleTestCase):
    def test_malformed_model_specs_raise_value_error_not_type_error(self):
        bad = [
            {**MLA, "kv_heads": "x"}, {**MLA, "head_dim": None}, {**MLA, "mla_qk_rope_head_dim": "64"},
            {**BASE, "experts": 8, "active_experts": "2", "expert_intermediate": 128, "intermediate": 0},
            {**BASE, "experts": 8, "active_experts": 1.5, "expert_intermediate": 128, "intermediate": 0},
            {**BASE, "experts": 8, "active_experts": True, "expert_intermediate": 128, "intermediate": 0},
            {**BASE, "gated": 1}, {**BASE, "qk_norm": 0}, {**BASE, "tied": "yes"},
            {**BASE, "attention_pattern": 5}, {**BASE, "ffn_pattern": 5},
            {**BASE, "attention_pattern": ['g'] * 4},
            {**BASE, "mlp_bias": 1}, {**BASE, "encoder_parameters": -1}, {**BASE, "encoder_parameters": True},
            {**BASE, "mtp_modules": "1"}, {**BASE, "layers": 4.0}, {**BASE, "intermediate": None},
            {**BASE, "sliding_window": "4"}, {**BASE, "linear_kind": ["mamba2"]},
            {**BASE, "attention": 3}, {**BASE, "attention": []},
        ]
        for value in bad:
            with self.subTest(value=str(value)[:90]):
                with self.assertRaises(ValueError):
                    spec_from_dict(value)

    def test_sizing_options_are_strictly_typed_for_every_kind(self):
        bad = [
            dict(shared_expert_ratio=None), dict(shared_expert_ratio=[]), dict(shared_expert_ratio=math.nan),
            dict(first_dense_layers=None), dict(first_dense_layers=True), dict(moe_layer_frequency=1.0),
            dict(moe_layer_frequency=True), dict(shared_expert_ratio=0.5), dict(kind="moe", shared_expert_ratio="0.5"),
            dict(kind="moe", active_fraction=math.inf), dict(kind="moe", active_fraction=math.nan),
            dict(kind="moe", linear_attention_fraction=math.nan),
            dict(kind="moe", linear_attention_fraction=0.5, linear_kind=["mamba2"]),
            dict(kind="moe", local_attention_fraction=0.5, sliding_window=True),
            dict(kind="moe", attention="mla", mla_kv_lora_rank=True),
            dict(kind="moe", mtp_modules=True),
        ]
        for options in bad:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    size_model(10_000_000, **options)


class CapacityRobustnessTests(SimpleTestCase):
    def test_capped_capacity_does_not_fail_when_minimum_model_cannot_be_sized(self):
        # A huge vocabulary and context make even the 10M minimum impossible to size on one node's memory/time.
        advice = suggest_capacity([{"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 1, "runtime": "kubernetes"}],
                                  constraints={"vocab": 2_000_000, "context": 10_000_000, "max_wall_days": 30})
        row = advice["clusters"][0]
        self.assertIsNone(row["largest_dense"])
        self.assertIsNone(row["largest_moe"])
        self.assertIsNone(row["memory_only_max_dense"])
        self.assertIsNone(advice["recommendation"])
        self.assertIn("sizing", row["limited_by"]["dense"])

    def test_plan_request_from_capacity_replays_through_the_planner(self):
        advice = suggest_capacity([H100], constraints={"max_wall_days": 30})
        dense = advice["clusters"][0]["largest_dense"]
        request = dense["plan_request"]
        self.assertEqual(set(request["cluster"]), {"accelerator", "runtime", "nodes", "gpus_per_node", "hourly_rate_per_gpu"})
        replay = plan_training(request["model"], request["training"], request["cluster"])
        self.assertTrue(replay["feasible"])
        self.assertEqual(replay["model"]["breakdown"]["total"], dense["model"]["actual_parameters"])
        self.assertEqual(replay["compute"]["tokens"], dense["summary"]["compute"]["tokens"])
        moe = advice["clusters"][0]["largest_moe"]
        self.assertTrue(plan_training(moe["plan_request"]["model"], moe["plan_request"]["training"], moe["plan_request"]["cluster"])["feasible"])


@override_settings(ALLOWED_HOSTS=["testserver"])
class FrontierApiRobustnessTests(TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(name="Robust", slug="robust")
        self.team = Team.all_objects.create(tenant_id=self.tenant.pk, name="Team", slug="team")
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.team, name="One", slug="one")
        self.engineer = self.client_for(Role.ENGINEER, "engineer")

    def client_for(self, role, name):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=self.project, name=name, role=role, secret_hash=hashed)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION="Bearer " + secret, HTTP_X_PROJECT_ID=str(self.project.pk))
        return client

    def test_non_object_json_bodies_are_rejected_with_400_not_500(self):
        for path in ("/api/v1/training-runs/frontier-plan/", "/api/v1/training-runs/frontier-plans/",
                     "/api/v1/training-runs/frontier-size-model/", "/api/v1/training-runs/frontier-capacity/"):
            for body in ([], "text", 5):
                with self.subTest(path=path, body=body):
                    response = self.engineer.post(path, body, format="json")
                    self.assertEqual(response.status_code, 400, response.content)

    def test_custom_runtime_plan_without_runner_is_refused_even_without_a_bundle(self):
        body = {"model": "pilot", "training": {"tokens": 1_000_000},
                "cluster": {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "custom"}}
        preview = self.engineer.post("/api/v1/training-runs/frontier-plan/", {**body, "include_bundle": False}, format="json")
        self.assertEqual(preview.status_code, 400, preview.content)
        saved = self.engineer.post("/api/v1/training-runs/frontier-plans/", {**body, "name": "No runner"}, format="json")
        self.assertEqual(saved.status_code, 400, saved.content)

    def test_catalog_never_exposes_server_paths_for_config_problems(self):
        with patch.dict("os.environ", {"MODELANVIL_FRONTIER_CONFIG": "/private/server/secret/frontier.toml"}):
            response = self.engineer.get("/api/v1/training-runs/frontier-catalog/")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["flavors"], [])
        self.assertNotIn("/private/server", response.content.decode())
        self.assertNotIn("flavor_file", response.content.decode())
        self.assertIn("<path>", body["flavors_error"])

    def test_capacity_accepts_flavors_with_training_keys_it_does_not_use_as_constraints(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        text = (
            'schema = "modelanvil.frontier-flavors.v1"\n'
            '[flavors.lab-flavor]\nlabel = "Lab"\nruntime = "kubernetes"\naccelerator = "h100-sxm-80"\n'
            'nodes = 1\ngpus_per_node = 8\ntier = "pilot"\n'
            'secret_env = ["TEST_CLUSTER_TOKEN"]\n'
            '[flavors.lab-flavor.training]\ncheckpoint_every_minutes = 15\nmicro_batch_size = 2\nparallel = { tensor = 1 }\n'
        )
        with TemporaryDirectory() as folder:
            path = Path(folder) / "frontier.toml"
            path.write_text(text)
            with patch.dict("os.environ", {"MODELANVIL_FRONTIER_CONFIG": str(path)}):
                response = self.engineer.post("/api/v1/training-runs/frontier-capacity/",
                                              {"flavors": ["lab-flavor"], "constraints": {"max_wall_days": 30}}, format="json")
                self.assertEqual(response.status_code, 200, response.content)
                preview = self.engineer.post("/api/v1/training-runs/frontier-plan/",
                                             {"flavor": "lab-flavor", "include_bundle": False}, format="json")
                self.assertEqual(preview.status_code, 200, preview.content)

    def test_vendor_runtime_with_custom_launch_kind_accepts_any_custom_runner(self):
        inline = {"name": "PI runner", "kind": "ssh", "command_template": "ssh gpu 'cd {bundle_dir} && ./go.sh'", "environment": {}}
        base = {"model": "pilot", "training": {"tokens": 1_000_000},
                "cluster": {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "prime-intellect"}}
        refused = self.engineer.post("/api/v1/training-runs/frontier-plan/", base, format="json")
        self.assertEqual(refused.status_code, 400, refused.content)
        accepted = self.engineer.post("/api/v1/training-runs/frontier-plan/", {**base, "custom_runner": inline}, format="json")
        self.assertEqual(accepted.status_code, 200, accepted.content)
        self.assertEqual(accepted.json()["plan"]["cluster"]["runtime"]["id"], "prime-intellect")
        self.assertIn("custom-runner.sh", accepted.json()["bundle"]["files"])

    def test_tenant_wide_custom_runner_is_listed_and_usable_in_a_project_plan(self):
        from modelanvil.compute.models import FrontierRunner
        wide = FrontierRunner.all_objects.create(tenant_id=self.tenant.pk, project=None, name="Tenant cluster",
                                                kind="ssh", command_template="ssh gpu {nodes} {bundle_dir}", created_by="admin")
        listed = self.engineer.get("/api/v1/custom-runners/")
        self.assertEqual(listed.status_code, 200)
        rows = listed.json()["results"] if isinstance(listed.json(), dict) else listed.json()
        self.assertIn(str(wide.runner_id), [str(row["runner_id"]) for row in rows])
        preview = self.engineer.post("/api/v1/training-runs/frontier-plan/", {
            "model": "pilot", "training": {"tokens": 1_000_000}, "runner_id": str(wide.runner_id),
            "cluster": {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8},
        }, format="json")
        self.assertEqual(preview.status_code, 200, preview.content)
        self.assertIn("custom-runner.sh", preview.json()["bundle"]["files"])
        # Tenant-wide names are unique even with a null project.
        with self.assertRaises(IntegrityError), transaction.atomic():
            FrontierRunner.all_objects.create(tenant_id=self.tenant.pk, project=None, name="Tenant cluster",
                                              kind="ssh", command_template="ssh gpu", created_by="admin")
