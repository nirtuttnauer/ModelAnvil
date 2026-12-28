import logging
import os
import pickle
import shutil
import tempfile
import traceback
from contextlib import contextmanager
from pathlib import Path

from django.conf import settings
from django.db import connection
from django.db.models.signals import post_save
from django.test import TransactionTestCase
from django.test import runner as django_runner
from django.test.runner import (
    DiscoverRunner,
    ParallelTestSuite,
    RemoteTestResult,
    RemoteTestRunner,
)


class RemoteFailure(AssertionError):
    """A worker's test failure whose exc_info could not be pickled."""


class RemoteError(Exception):
    """A worker's test error whose exc_info could not be pickled."""


def picklable_exc_info(err):
    """Return err, or a picklable stand-in that carries its formatted traceback.

    Parallel workers send results to the parent with pickle. Tracebacks need
    tblib to pickle, and some exceptions hold objects that never pickle. Django
    raises in the worker for either case, which kills the whole run with
    "cannot pickle 'traceback' object" instead of reporting the one failing test.
    """
    if err is None:
        return err
    try:
        pickle.loads(pickle.dumps(err))
        return err
    except Exception:
        exc_type, exc_value, tb = err
        text = "".join(traceback.format_exception(exc_type, exc_value, tb)).rstrip()
        cls = RemoteFailure if issubclass(exc_type, AssertionError) else RemoteError
        return cls, cls(f"(traceback from parallel worker)\n{text}"), None


class PicklableRemoteTestResult(RemoteTestResult):
    def addError(self, test, err):
        super().addError(test, picklable_exc_info(err))

    def addFailure(self, test, err):
        super().addFailure(test, picklable_exc_info(err))

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, picklable_exc_info(err))

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, picklable_exc_info(err))


class PicklableRemoteTestRunner(RemoteTestRunner):
    resultclass = PicklableRemoteTestResult


def _set_device_lock_root(root):
    # Subprocesses started by tests read the environment, not settings.
    settings.MODELANVIL_DEVICE_LOCK_ROOT = str(root)
    os.environ["MODELANVIL_DEVICE_LOCK_ROOT"] = str(root)


def _init_worker(*args, **kwargs):
    django_runner._init_worker(*args, **kwargs)
    # Device leases are host-wide flocks. Workers sharing one lock directory
    # would see each other's leases as "device busy", so each gets its own.
    base = Path(settings.MODELANVIL_DEVICE_LOCK_ROOT)
    _set_device_lock_root(base / f"worker-{django_runner._worker_id}")


class PicklableParallelTestSuite(ParallelTestSuite):
    init_worker = _init_worker
    runner_class = PicklableRemoteTestRunner


def refuse_unnamed_audit(sender, instance, created, **kwargs):
    """Fail the test that made a request whose audit event does not say who asked for it."""
    from modelanvil.core.tenancy import get_active_request
    request = get_active_request()
    if created and request is not None and instance.actor_type in ("", "system"):
        raise AssertionError(f"{request.method} {request.path} wrote the audit event {instance.action} without naming who asked. "
                             "Use record_audit in code that answers a request.")


@contextmanager
def emptying_allowed():
    """For tests that empty the whole database: the rules that protect the history would refuse it."""
    from modelanvil.core.audit_protection import install_rules, missing_rules, remove_rules
    protected = not missing_rules(connection)  # tests of old migrations run on a database that has none yet
    if protected:
        remove_rules(connection)
    try:
        yield
    finally:
        if protected:
            install_rules(connection)


def _allow_emptying_after_tests():
    """Tests with real transactions end by emptying every table."""
    teardown = TransactionTestCase._fixture_teardown
    if getattr(teardown, 'allows_emptying', False):
        return

    def _fixture_teardown(self):
        with emptying_allowed():
            teardown(self)
    _fixture_teardown.allows_emptying = True
    TransactionTestCase._fixture_teardown = _fixture_teardown


class Runner(DiscoverRunner):
    parallel_test_suite = PicklableParallelTestSuite

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # SQLite runs do not select pg tests. `--tag=pg` still runs them.
        if connection.vendor != "postgresql" and "pg" not in self.tags:
            self.exclude_tags.add("pg")

    def setup_test_environment(self, **kwargs):
        super().setup_test_environment(**kwargs)
        from modelanvil.core.models import AuditEvent
        post_save.connect(refuse_unnamed_audit, sender=AuditEvent, dispatch_uid="refuse-unnamed-audit")
        _allow_emptying_after_tests()
        # Tests create many jobs and runs; keep their INFO events off the console.
        # The in-app log buffer still records them.
        for handler in logging.getLogger("modelanvil.events").handlers:
            if type(handler) is logging.StreamHandler:
                handler.setLevel(logging.WARNING)
        # Keep test leases off the real device lock directory, so a test run
        # never reports a device busy because a local server holds it.
        self._saved_device_lock_root = (
            settings.MODELANVIL_DEVICE_LOCK_ROOT,
            os.environ.get("MODELANVIL_DEVICE_LOCK_ROOT"),
        )
        self._device_lock_root = tempfile.mkdtemp(prefix="modelanvil-test-devices-")
        _set_device_lock_root(self._device_lock_root)

    def teardown_test_environment(self, **kwargs):
        saved_setting, saved_env = self._saved_device_lock_root
        settings.MODELANVIL_DEVICE_LOCK_ROOT = saved_setting
        if saved_env is None:
            os.environ.pop("MODELANVIL_DEVICE_LOCK_ROOT", None)
        else:
            os.environ["MODELANVIL_DEVICE_LOCK_ROOT"] = saved_env
        shutil.rmtree(self._device_lock_root, ignore_errors=True)
        super().teardown_test_environment(**kwargs)
