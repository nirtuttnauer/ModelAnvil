"""Flavored config and the .env secret boundary."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.test import SimpleTestCase

from modelanvil.runners.training.frontier.flavors import DEFAULT_FILE, SCHEMA, flavor_rows, load_flavors, resolve_flavor
from modelanvil.runners.training.frontier.planner import plan_training

ROOT = Path(__file__).resolve().parents[4]


class FlavorConfigTests(SimpleTestCase):
    def test_repository_flavors_load_and_cover_pilot_through_frontier(self):
        flavors = load_flavors()
        self.assertIn("nebius-pilot-h100", flavors)
        self.assertIn("nebius-lab-h200", flavors)
        self.assertIn("nebius-frontier-h200", flavors)
        self.assertIn("colab-pilot-a100", flavors)
        self.assertIn("runpod-pilot-h100", flavors)
        self.assertIn("owned-slurm-lab", flavors)
        for new_flavor in ("skypilot-aws-pilot", "runpod-clusters-lab", "together-lab-h200",
                           "coreweave-gb200-frontier-lite", "aws-hyperpod-lab", "gcp-vertex-lab", "azure-ml-lab"):
            self.assertIn(new_flavor, flavors)
        tiers = {entry["tier"] for entry in flavors.values()}
        self.assertTrue({"pilot", "lab", "frontier-lite", "frontier"} <= tiers)
        for entry in flavors.values():
            self.assertEqual(entry["flavor_file"], str(DEFAULT_FILE))
            self.assertTrue(entry["label"])
            self.assertLessEqual(entry["nodes"] * entry["gpus_per_node"], 65536)

    def test_every_flavor_resolves_to_a_feasible_plan(self):
        for flavor_id in load_flavors():
            with self.subTest(flavor=flavor_id):
                resolved = resolve_flavor(flavor_id)
                plan = plan_training(resolved["model"], resolved["training"], resolved["cluster"])
                self.assertTrue(plan["feasible"], plan["advice"])
                self.assertEqual(plan["cluster"]["runtime"]["id"], resolved["cluster"]["runtime"])

    def test_every_flavor_secret_name_is_in_the_env_example_and_env_is_ignored(self):
        example = (ROOT / ".env.example").read_text()
        gitignore = (ROOT / ".gitignore").read_text().splitlines()
        self.assertIn(".env", gitignore)
        self.assertIn(".env.*", gitignore)
        self.assertIn("!.env.example", gitignore)
        names = {name for entry in load_flavors().values() for name in entry["secret_env"]}
        self.assertTrue(names)
        for name in names:
            self.assertRegex(example, rf"(?m)^{name}=")
        for vendor_name in ("NEBIUS_IAM_TOKEN", "RUNPOD_API_KEY", "TOGETHER_API_KEY", "LAMBDA_API_KEY",
                            "FLUIDSTACK_API_KEY", "CRUSOE_ACCESS_KEY_ID", "COREWEAVE_API_TOKEN",
                            "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION",
                            "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_PROJECT",
                            "AZURE_TENANT_ID", "AZURE_CLIENT_ID", "AZURE_CLIENT_SECRET", "AZURE_SUBSCRIPTION_ID",
                            "OCI_CLI_USER", "OCI_CLI_TENANCY", "KUBECONFIG", "SLURM_SSH_HOST",
                            "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "VAST_API_KEY", "SF_API_KEY",
                            "HYPERSTACK_API_KEY", "DIGITALOCEAN_TOKEN", "IBMCLOUD_API_KEY", "SCW_ACCESS_KEY",
                            "VERDA_CLIENT_ID", "PRIME_API_KEY", "JL_API_KEY", "YOTTA_API_KEY",
                            "E2E_NETWORKS_API_KEY", "OVH_APPLICATION_KEY", "BASETEN_API_KEY",
                            "FIREWORKS_API_KEY", "GENESISCLOUD_TOKEN"):
            self.assertRegex(example, rf"(?m)^{vendor_name}=")
        # The example carries names and blanks, never a credential value.
        example_values = [line.split("=", 1)[1].strip() for line in example.splitlines()
                          if "=" in line and not line.lstrip().startswith("#")]
        self.assertTrue(all(value in ("", "postgresql", "5432", "frontier.toml") for value in example_values), example_values)
        # The flavored config never stores a secret value.
        text = (ROOT / "frontier.toml").read_text().lower()
        self.assertNotIn("api_key =", text)
        self.assertNotIn("password =", text)

    def test_secret_presence_is_reported_but_values_never_are(self):
        secret = "value-that-must-not-appear-in-any-response"
        with patch.dict(os.environ, {"NEBIUS_IAM_TOKEN": secret}):
            rows = flavor_rows()
            payload = json.dumps(rows)
            self.assertNotIn(secret, payload)
            nebius = next(row for row in rows if row["id"] == "nebius-pilot-h100")
            self.assertEqual(nebius["secrets_ready"], {"NEBIUS_IAM_TOKEN": True, "NEBIUS_PROJECT_ID": False})

    def test_resolve_flavor_merges_explicit_values_over_defaults(self):
        resolved = resolve_flavor("nebius-frontier-h200", cluster={"nodes": 32}, training={"mfu": 0.42})
        self.assertEqual(resolved["flavor"], "nebius-frontier-h200")
        self.assertEqual(resolved["model"], "frontier")
        self.assertEqual(resolved["cluster"]["nodes"], 32)
        self.assertEqual(resolved["cluster"]["gpus_per_node"], 8)
        self.assertEqual(resolved["cluster"]["accelerator"], "h200-sxm-141")
        self.assertEqual(resolved["cluster"]["runtime"], "nebius")
        self.assertEqual(resolved["training"]["mfu"], 0.42)
        self.assertEqual(resolved["training"]["precision"], "bf16")
        self.assertIn("NEBIUS_IAM_TOKEN", resolved["secret_env"])
        self.assertNotIn("NEBIUS_API_KEY", resolved["secret_env"])
        with patch.dict(os.environ, {"MODELANVIL_FRONTIER_CONFIG": str(DEFAULT_FILE)}):
            self.assertEqual(load_flavors()["nebius-pilot-h100"]["runtime"], "nebius")
        for bad in ("no-such-flavor", "Nebius", 7, ""):
            with self.assertRaises(ValueError):
                resolve_flavor(bad)

    def test_rack_nodes_is_merged_into_the_cluster_and_validated(self):
        resolved = resolve_flavor("coreweave-gb200-frontier-lite")
        self.assertEqual(resolved["cluster"]["rack_nodes"], 18)
        self.assertEqual(resolved["cluster"]["gpus_per_node"], 4)
        self.assertEqual(resolved["cluster"]["nodes"], 18)
        plan = plan_training(resolved["model"], resolved["training"], resolved["cluster"])
        self.assertTrue(plan["feasible"], plan["advice"])
        self.assertEqual(plan["cluster"]["rack_nodes"], 18)
        self.assertEqual(plan["cluster"]["nvlink_domains"], 1)
        overridden = resolve_flavor("coreweave-gb200-frontier-lite", cluster={"rack_nodes": 4, "nodes": 18})
        self.assertEqual(overridden["cluster"]["rack_nodes"], 4)
        with self.assertRaises(ValueError):
            plan_training("frontier-lite", {}, overridden["cluster"])
        base = (ROOT / "frontier.toml").read_text()
        for bad_rack in ("0", "4097", "-1", '"18"'):
            with self.subTest(rack=bad_rack), TemporaryDirectory() as folder:
                path = Path(folder) / "frontier.toml"
                path.write_text(base.replace("rack_nodes = 18", f"rack_nodes = {bad_rack}", 1))
                with self.assertRaises(ValueError):
                    load_flavors(path)

    def test_flavor_accelerator_must_be_supported_by_its_runtime(self):
        bad = f'''schema = "{SCHEMA}"
as_of = "2026-12-30"

[flavors.mismatch]
runtime = "colab"
accelerator = "h200-sxm-141"
nodes = 1
gpus_per_node = 1
tier = "pilot"
'''
        with TemporaryDirectory() as folder:
            path = Path(folder) / "frontier.toml"
            path.write_text(bad)
            with self.assertRaisesRegex(ValueError, "not supported by runtime"):
                load_flavors(path)

    def test_broken_config_files_are_refused_with_a_reason(self):
        base = (ROOT / "frontier.toml").read_text()
        cases = {
            "schema": base.replace(SCHEMA, "something-else"),
            "unknown section": f"schema = \"{SCHEMA}\"\nwhat = 1\n" + base.split("\n", 2)[2],
            "unknown field": base.replace('label = "Nebius pilot: 1 node x 8 H100"', 'label = "x"\napi_key = "secret"'),
            "render runtime": base.replace('runtime = "nebius"', 'runtime = "render"', 1),
            "bad tier": base.replace('tier = "pilot"', 'tier = "unobtainium"', 1),
            "bad secret": base.replace('secret_env = ["NEBIUS_IAM_TOKEN", "NEBIUS_PROJECT_ID"]', 'secret_env = ["lower-case"]', 1),
            "bad training": base.replace("mfu = 0.35", "made_up = 0.35", 1),
            "bad nodes": base.replace("nodes = 128", "nodes = 0", 1),
            "not toml": "schema = [",
        }
        for name, text in cases.items():
            with self.subTest(case=name), TemporaryDirectory() as folder:
                path = Path(folder) / "frontier.toml"
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load_flavors(path)
        with TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                load_flavors(Path(folder) / "missing.toml")
