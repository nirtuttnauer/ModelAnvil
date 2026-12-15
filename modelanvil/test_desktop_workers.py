"""Tests for desktop recipe and specialist worker supervision (#289)."""

import tempfile
from pathlib import Path
from unittest import mock

from django.test import SimpleTestCase

from modelanvil import desktop


class DesktopManagedWorkerTests(SimpleTestCase):
    def test_run_service_dispatches_recipes_and_specialists(self):
        with mock.patch("django.core.management.call_command") as call_cmd:
            desktop.run_service("recipes", None)
            desktop.run_service("specialists", None)
            self.assertEqual(
                [c.args[0] for c in call_cmd.call_args_list],
                ["run_recipes", "run_specialists"],
            )

    def test_supervisor_surfaces_crash_and_cleans_up_on_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            sup = desktop.ManagedWorkerSupervisor(data_dir, "recipes")
            self.assertIn("--service", sup.command())
            self.assertIn("recipes", sup.command())

            class FakeProc:
                def __init__(self):
                    self.pid = 4242
                    self.terminated = False
                    self._rc = None

                def poll(self):
                    return self._rc

                def wait(self, timeout=None):
                    if self._rc is None:
                        sup.log_path.write_text("Traceback...\nRuntimeError: missing optional runtime\n", encoding="utf-8")
                        self._rc = 1
                        sup._stop.set()
                    return self._rc

                def terminate(self):
                    self.terminated = True
                    self._rc = 0

                def kill(self):
                    self._rc = -9

            fake = FakeProc()
            with mock.patch("modelanvil.desktop.subprocess.Popen", return_value=fake):
                sup._stop.clear()
                # Run one loop iteration where child exits with code 1 before stop is set
                sup.log_path.parent.mkdir(parents=True, exist_ok=True)
                with mock.patch.object(sup._stop, "is_set", side_effect=[False, False, True]):
                    with mock.patch.object(sup._stop, "wait", return_value=True):
                        sup.run()

            snap = sup.snapshot()
            self.assertEqual(snap["service"], "recipes")
            self.assertEqual(snap["status"], "failed")
            self.assertEqual(snap["last_exit_code"], 1)
            self.assertIn("missing optional runtime", snap["last_error"])

            # Verify stop() terminates an active child cleanly
            running = FakeProc()
            sup._child = running
            sup.stop()
            self.assertTrue(running.terminated)
            self.assertEqual(sup.snapshot()["status"], "stopped")
