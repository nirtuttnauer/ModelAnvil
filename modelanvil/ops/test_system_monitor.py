"""System monitor samples report only what the host shows, and stay gated."""
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.identity.models import ApiKey, Role, Tenant, generate_api_key
from modelanvil.ops import system_monitor as monitor

NVIDIA = "0, NVIDIA RTX 4090, 2048, 24564, 37\n1, NVIDIA RTX 4090, bad, 24564, 0\n"
MEMINFO = "MemTotal:       16384000 kB\nMemFree:         1000000 kB\nMemAvailable:    4096000 kB\n"


class SampleTests(SimpleTestCase):
    def test_nvidia_rows_are_parsed_and_unreadable_values_stay_unknown(self):
        with patch.object(monitor, "_run", return_value=NVIDIA):
            devices = monitor.nvidia_gpus()
        self.assertEqual([d["id"] for d in devices], ["cuda:0", "cuda:1"])
        self.assertEqual(devices[0]["memory_used_bytes"], 2048 * 1024 ** 2)
        self.assertEqual(devices[0]["utilization_percent"], 37.0)
        self.assertIsNone(devices[1]["memory_used_bytes"])

    def test_missing_vendor_tools_report_no_gpus_instead_of_guessing(self):
        with patch.object(monitor, "_run", return_value=None), patch.object(monitor.sys, "platform", "linux"):
            self.assertEqual(monitor.gpu_sample({"used_bytes": 1, "total_bytes": 2}), [])

    def test_amd_json_is_parsed(self):
        data = '{"card0": {"VRAM Total Memory (B)": "17163091968", "VRAM Total Used Memory (B)": "1073741824", "GPU use (%)": "5"}}'
        with patch.object(monitor, "_run", side_effect=lambda command: None if command[0] == "nvidia-smi" else data), \
                patch.object(monitor.sys, "platform", "linux"):
            devices = monitor.gpu_sample({"used_bytes": None, "total_bytes": None})
        self.assertEqual(devices[0]["id"], "rocm:0")
        self.assertEqual(devices[0]["memory_percent"], 6.3)

    def test_apple_silicon_reports_the_shared_memory_pool(self):
        with patch.object(monitor, "_run", return_value=None), patch.object(monitor.sys, "platform", "darwin"), \
                patch.object(monitor.platform, "machine", return_value="arm64"):
            devices = monitor.gpu_sample({"used_bytes": 8, "total_bytes": 16})
        self.assertEqual(devices[0]["memory_scope"], "shared_unified")
        self.assertEqual(devices[0]["memory_percent"], 50.0)

    def test_linux_memory_uses_mem_available(self):
        with patch.object(monitor.sys, "platform", "linux"), patch.object(monitor.Path, "read_text", return_value=MEMINFO):
            memory = monitor.memory_sample()
        self.assertEqual(memory["total_bytes"], 16384000 * 1024)
        self.assertEqual(memory["used_bytes"], (16384000 - 4096000) * 1024)
        self.assertEqual(memory["percent"], 75.0)

    def test_cpu_percent_comes_from_two_proc_stat_readings(self):
        with patch.object(monitor, "_proc_stat", side_effect=[(100, 1000), (150, 1100)]), patch.object(monitor.time, "sleep"):
            self.assertEqual(monitor.cpu_sample()["percent"], 50.0)

    def test_disk_walks_up_to_an_existing_directory(self):
        disk = monitor.disk_sample("/definitely/not/a/real/path/artifacts")
        self.assertIsNotNone(disk["total_bytes"])

    def test_samples_are_cached_between_tabs(self):
        monitor._cache.update(at=0.0, value=None)
        with patch.object(monitor, "sample", return_value={"schema_version": 1}) as sample:
            monitor.cached_sample("/tmp")
            monitor.cached_sample("/tmp")
        sample.assert_called_once()
        monitor._cache.update(at=0.0, value=None)


@override_settings(ALLOWED_HOSTS=["testserver"])
class EndpointTests(TestCase):
    def client_for(self, role):
        tenant = Tenant.objects.create(name=f"Monitor {role}", slug=f"monitor-{role}")
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=tenant, name="Monitor", role=role, secret_hash=hashed)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION="Bearer " + secret)
        return client

    def setUp(self):
        monitor._cache.update(at=0.0, value=None)

    def test_requires_authentication_and_engineer_role(self):
        self.assertEqual(APIClient().get("/api/v1/system/resources/").status_code, 401)
        self.assertEqual(self.client_for(Role.VIEWER).get("/api/v1/system/resources/").status_code, 403)

    def test_engineer_gets_a_live_sample(self):
        response = self.client_for(Role.ENGINEER).get("/api/v1/system/resources/")
        self.assertEqual(response.status_code, 200, response.content)
        body = response.json()
        self.assertEqual(body["schema_version"], 1)
        self.assertEqual(set(body), {"schema_version", "sampled_at", "cpu", "memory", "disk", "gpus"})
        self.assertEqual(response["Cache-Control"], "private, no-store")

    @override_settings(MODELANVIL_SYSTEM_MONITOR=False)
    def test_installation_can_turn_it_off(self):
        self.assertEqual(self.client_for(Role.OWNER).get("/api/v1/system/resources/").status_code, 404)
