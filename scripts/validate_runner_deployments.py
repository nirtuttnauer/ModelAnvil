#!/usr/bin/env python3
"""Offline validation for runner shell/install, Compose profiles and Helm scaffolding."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd=ROOT, env=None, check=True):
    return subprocess.run(args, cwd=cwd, env=env, check=check, text=True, capture_output=True)


class RunnerDeploymentValidation(unittest.TestCase):
    def compose_env(self):
        return {
            **os.environ,
            "MODELANVIL_URL": "https://control.example",
            "MODELANVIL_WORKER_TOKEN": "mkw_" + "a" * 43,
            "MODELANVIL_WORKER_ID": "11",
            "MODELANVIL_GPU_WORKER_TOKEN": "mkw_" + "b" * 43,
            "MODELANVIL_GPU_WORKER_ID": "22",
            "MODELANVIL_EXECUTOR": "trusted.cpu:execute",
            "MODELANVIL_GPU_EXECUTOR": "trusted.gpu:execute",
        }

    def test_shell_syntax(self):
        for path in (ROOT / "deploy/runner").glob("*.sh"):
            run("bash", "-n", str(path))

    def test_compose_profiles_have_distinct_identities_pools_and_volumes(self):
        base = ("docker", "compose", "--profile", "cpu", "-f", "deploy/runner/compose.yaml", "config", "--format", "json")
        cpu = json.loads(run(*base, env=self.compose_env()).stdout)
        self.assertEqual(set(cpu["services"]), {"runner"})
        gpu_base = ("docker", "compose", "--profile", "gpu", "-f", "deploy/runner/compose.yaml",
                    "config", "--format", "json")
        gpu = json.loads(run(*gpu_base, env=self.compose_env()).stdout)
        self.assertEqual(set(gpu["services"]), {"runner-gpu"})
        cpu_env = cpu["services"]["runner"]["environment"]
        gpu_env = gpu["services"]["runner-gpu"]["environment"]
        self.assertNotEqual(cpu_env["MODELANVIL_WORKER_ID"], gpu_env["MODELANVIL_WORKER_ID"])
        self.assertNotEqual(cpu_env["MODELANVIL_WORKER_TOKEN"], gpu_env["MODELANVIL_WORKER_TOKEN"])
        self.assertNotEqual(cpu_env["MODELANVIL_POOL"], gpu_env["MODELANVIL_POOL"])
        self.assertNotEqual(cpu_env["MODELANVIL_EXECUTOR"], gpu_env["MODELANVIL_EXECUTOR"])
        cpu_volumes = cpu["services"]["runner"]["volumes"]
        gpu_volumes = gpu["services"]["runner-gpu"]["volumes"]
        self.assertNotEqual(cpu_volumes[0]["source"], gpu_volumes[0]["source"])
        both = json.loads(run("docker", "compose", "--profile", "cpu", "--profile", "gpu",
                              "-f", "deploy/runner/compose.yaml", "config", "--format", "json",
                              env=self.compose_env()).stdout)
        self.assertEqual(set(both["services"]), {"runner", "runner-gpu"})

    def helm(self, *args, check=True):
        return run("helm", "template", "validation", "deploy/helm", *args, check=check)

    def test_default_chart_does_not_render_broken_workloads(self):
        rendered = self.helm().stdout
        self.assertNotIn("kind: Deployment", rendered)
        self.assertNotIn("kind: Service", rendered)

    def test_worker_requires_https_and_explicit_executor(self):
        worker = ("--set", "worker.enabled=true")
        self.assertNotEqual(self.helm(*worker, check=False).returncode, 0)
        self.assertNotEqual(self.helm(*worker, "--set", "worker.endpoint=http://127.0.0.1:8000/api/v1/workers/",
                                     "--set", "worker.executor=trusted.cpu:execute", check=False).returncode, 0)
        self.assertNotEqual(self.helm(*worker, "--set", "worker.endpoint=https://control.example/api/v1/workers/",
                                     check=False).returncode, 0)
        rendered = self.helm(*worker, "--set", "worker.endpoint=https://control.example/api/v1/workers/",
                             "--set", "worker.executor=trusted.cpu:execute").stdout
        self.assertIn("https://control.example/api/v1/workers/", rendered)
        self.assertIn("trusted.cpu:execute", rendered)
        self.assertNotIn("kind: Service", rendered)

    def test_incomplete_api_cannot_be_enabled_accidentally(self):
        failed = self.helm("--set", "api.enabled=true", check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("incomplete", failed.stderr)

    def test_installer_is_standalone_and_escapes_generated_paths(self):
        with tempfile.TemporaryDirectory(prefix="modelanvil runner ") as temporary:
            temp = Path(temporary)
            checkout = temp / "checkout $cash'quote"
            install = temp / "install $cash'quote"
            shutil.copytree(ROOT / "deploy/runner", checkout / "deploy/runner")
            for name in ("modelanvil", "contracts", "catalog"):
                shutil.copytree(ROOT / name, checkout / name)
            for name in ("requirements.txt", "requirements.gpu.txt", "VERSION", "LICENSE", "NOTICE"):
                shutil.copy2(ROOT / name, checkout / name)
            fake_bin = temp / "bin"
            fake_bin.mkdir()
            fake_python = fake_bin / "python3"
            fake_python.write_text(
                "#!/usr/bin/env bash\nset -eu\n"
                'if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then\n'
                '  mkdir -p "$3/bin"\n'
                f'  cp "{fake_python}" "$3/bin/python"\n'
                "  exit 0\nfi\n"
                'if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then exit 0; fi\n'
                f'exec "{sys.executable}" "$@"\n'
            )
            fake_python.chmod(0o755)
            env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"}
            run(str(checkout / "deploy/runner/install.sh"), "--dir", str(install), cwd=temp, env=env)
            shutil.rmtree(checkout)
            inventory = json.loads(run(str(install / "start-runner.sh"), "--detect-hardware", cwd=temp).stdout)
            self.assertTrue(inventory["diagnostic_only"])
            self.assertFalse(inventory["schedulable_capacity"])
            missing = run(str(install / "start-runner.sh"), "--once", cwd=temp, check=False, env={
                **os.environ, "MODELANVIL_URL": "https://control.example", "MODELANVIL_WORKER_ID": "1",
                "MODELANVIL_POOL": "cpu", "MODELANVIL_WORKER_TOKEN": "mkw_" + "a" * 43,
            })
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("MODELANVIL_EXECUTOR", missing.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
