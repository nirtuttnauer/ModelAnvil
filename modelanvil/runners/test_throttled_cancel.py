"""Cancellation checks during streaming are rate limited, so a heartbeat callback is not run per token."""
from unittest import TestCase

from modelanvil.runners.inference import throttled_cancel


class ThrottledCancel(TestCase):
    def setUp(self):
        self.now = [100.0]
        self.calls = []

    def check(self, answers, interval=0.2):
        answers = iter(answers)

        def cancelled():
            self.calls.append(self.now[0])
            return next(answers)
        return throttled_cancel(cancelled, interval, clock=lambda: self.now[0])

    def test_first_check_asks_and_later_checks_wait_for_the_interval(self):
        check = self.check([False, False])
        self.assertFalse(check())
        for _ in range(50):
            self.assertFalse(check())
        self.assertEqual(self.calls, [100.0])
        self.now[0] += 0.2
        self.assertFalse(check())
        self.assertEqual(self.calls, [100.0, 100.2])

    def test_cancellation_is_seen_within_one_interval_and_sticks(self):
        check = self.check([False, True])
        self.assertFalse(check())
        self.now[0] += 0.25
        self.assertTrue(check())
        self.now[0] += 5
        self.assertTrue(check())
        self.assertEqual(len(self.calls), 2)

    def test_errors_from_the_callback_propagate(self):
        def deadline():
            raise RuntimeError('Recipe generation exceeded its row deadline.')
        with self.assertRaises(RuntimeError):
            throttled_cancel(deadline)()


class WarmChatTuning(TestCase):
    def test_chat_state_cache_only_with_the_experimental_flag(self):
        from unittest.mock import patch
        from modelanvil.runners.gguf_runtime import resolve_tuning
        from modelanvil.runners.inference import warm_chat_tuning
        with patch.dict('os.environ', {}, clear=True):
            self.assertEqual(resolve_tuning(warm_chat_tuning())['cache_ram_mib'], 0)
        with patch.dict('os.environ', {'MODELANVIL_EXPERIMENTAL_KERNELS': '1'}):
            self.assertEqual(resolve_tuning(warm_chat_tuning())['cache_ram_mib'], 256)
