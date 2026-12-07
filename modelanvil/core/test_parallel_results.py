import pickle
import sys
import threading
import unittest

from django.test import SimpleTestCase

from modelanvil.core.test_runner import (
    PicklableRemoteTestResult,
    RemoteError,
    RemoteFailure,
    picklable_exc_info,
)


def _exc_info(exc):
    try:
        raise exc
    except BaseException:
        return sys.exc_info()


class PicklableExcInfoTests(SimpleTestCase):
    def test_picklable_error_passes_through(self):
        err = (ValueError, ValueError("plain"), None)
        self.assertIs(picklable_exc_info(err), err)

    def test_traceback_is_replaced_with_its_text(self):
        err = _exc_info(RuntimeError("boom"))
        if err[2] is not None:
            try:
                pickle.dumps(err)
            except TypeError:
                pass
            else:
                self.skipTest("tblib makes tracebacks picklable here")
        exc_type, value, tb = picklable_exc_info(err)
        self.assertIs(exc_type, RemoteError)
        self.assertIsNone(tb)
        self.assertIn("RuntimeError: boom", str(value))
        self.assertIn("_exc_info", str(value))
        pickle.loads(pickle.dumps((exc_type, value, tb)))

    def test_unpicklable_exception_keeps_failure_kind(self):
        exc = AssertionError("1 != 2")
        exc.lock = threading.Lock()
        exc_type, value, tb = picklable_exc_info((AssertionError, exc, None))
        self.assertIs(exc_type, RemoteFailure)
        self.assertIsInstance(value, AssertionError)
        self.assertIn("AssertionError: 1 != 2", str(value))
        pickle.loads(pickle.dumps((exc_type, value, tb)))

    def test_remote_result_records_unpicklable_errors(self):
        class Sample(unittest.TestCase):
            def runTest(self):
                pass

        result = PicklableRemoteTestResult()
        test = Sample()
        exc = RuntimeError("lock")
        exc.lock = threading.Lock()
        result.startTest(test)
        result.addError(test, _exc_info(exc))
        result.addFailure(test, _exc_info(AssertionError("no")))
        events = pickle.loads(pickle.dumps(result.events))
        kinds = [event[0] for event in events if event[0] in {"addError", "addFailure"}]
        self.assertEqual(kinds, ["addError", "addFailure"])
        self.assertFalse(result.wasSuccessful())
