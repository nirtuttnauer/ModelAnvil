"""Every step of a build against every fault: the process is killed, the network drops, the disk fills up, the clock jumps.

One command runs one of them, here a full disk while training:

    python manage.py test modelanvil.builds.test_faults -k train_disk_full

fault_run.py carries the build in a process of its own. Each case starts from a copy of a good build taken right before
the step, breaks one thing there, and must end as if nothing had happened: the same number of examples, one training
run, one deployment and the same blind test. docs/engineering/build-faults.md explains the table.
"""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

from django.conf import settings
from django.test import SimpleTestCase

from modelanvil.builds.fault_run import ASKING, FAULTS
from modelanvil.builds.models import STEPS




class FaultCase:
    """The cases of one fault. A class for each, so parallel test runs share them out."""
    fault = ''

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.home = Path(folder.name)
        cls.child(cls.home, 'prepare')
        cls.good = cls.child(cls.home / 'work', 'run')

    @staticmethod
    def child(home, *arguments, expected=0):
        done = subprocess.run([sys.executable, '-m', 'modelanvil.builds.fault_run', str(home), *arguments], cwd=settings.BASE_DIR,
                              capture_output=True, text=True, timeout=240, env={**os.environ, 'PYTHONUTF8': '1'})
        if done.returncode != expected:
            raise AssertionError(f'{arguments} ended with {done.returncode}:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}')
        return next((json.loads(line[7:]) for line in done.stdout.splitlines() if line.startswith('RESULT ')), None)

    def check(self, step):
        home = self.home / f'{step}-{self.fault}'
        shutil.copytree(self.home / step, home)
        if self.fault == 'kill':
            self.child(home, 'run', step, 'kill', expected=-signal.SIGKILL if os.name != 'nt' else 1)
            result = self.child(home, 'run')
        else:
            result = self.child(home, 'run', step, self.fault)
            self.assertTrue(result['struck'], 'the fault never happened')
        self.saw(step, result['seen'], result)
        self.assertEqual((result['status'], result['error']), ('completed', ''), result['seen'])
        self.assertEqual((result['written'], result['inputs'], result['examples']), (54, 54, 54), 'no example lost or written twice')
        self.assertEqual((len(result['tests']), result['cases'], result['verdict']), (30, 30, 'better'))
        self.assertEqual((result['runs'], result['deployed']), (1, 1), 'trained once and deployed once')
        self.assertEqual(result['steps'], {s: 'skipped' if s in ('approve', 'package') else 'done' for s in STEPS})
        if step in STEPS[STEPS.index('test') + 1:]:
            self.assertEqual(result['tests'], self.good['tests'], 'the blind test stays the same')

    def saw(self, step, seen, result):
        """What the build said while the fault lasted."""


class KillTests(FaultCase, SimpleTestCase):
    fault = 'kill'

    def saw(self, step, seen, result):
        self.assertEqual([item['status'] for item in seen], ['claimed'], 'another runner takes over once, by itself')
        self.assertLessEqual(seen[0]['minutes'], 10)


class NetworkTests(FaultCase, SimpleTestCase):
    fault = 'network'

    def saw(self, step, seen, result):
        if step in ASKING:
            self.assertEqual(result['refused'], 4, 'asked again three times')
            self.assertRegex(seen[0]['error'], r'failed: External generation failed; check the selected endpoint, credential and provider limits\.$')
        else:  # nothing in these steps leaves the computer
            self.assertEqual((result['refused'], [item['error'] for item in seen]), (0, ['']))


class DiskFullTests(FaultCase, SimpleTestCase):
    """Not one write works, so the build cannot even say so. It waits and goes on by itself."""
    fault = 'disk_full'

    def saw(self, step, seen, result):
        self.assertGreater(result['refused'], 0)
        self.assertNotIn('failed', [item['status'] for item in seen], seen)


class DiskNearlyFullTests(FaultCase, SimpleTestCase):
    """One large write fails and small ones still work, so the build can say what it waits for."""
    fault = 'disk_nearly_full'

    def saw(self, step, seen, result):
        self.assertEqual(result['refused'], 1)
        self.assertNotIn('failed', [item['status'] for item in seen], seen)
        if step in (*ASKING, 'train'):
            self.assertTrue(seen[0]['note'].startswith('Waiting for disk space'), seen)


class ClockForwardTests(FaultCase, SimpleTestCase):
    """Asleep for four days in the middle of a step."""
    fault = 'clock_forward'

    def saw(self, step, seen, result):
        self.assertEqual(seen, [])


class ClockBackTests(FaultCase, SimpleTestCase):
    fault = 'clock_back'

    def saw(self, step, seen, result):
        self.assertEqual(seen, [])


CLASSES = (KillTests, NetworkTests, DiskFullTests, DiskNearlyFullTests, ClockForwardTests, ClockBackTests)
for case in CLASSES:
    for name in STEPS:
        setattr(case, f'test_{name}_{case.fault}', lambda self, step=name: self.check(step))


class TableTests(SimpleTestCase):
    def test_every_step_meets_every_fault(self):
        self.assertEqual({case.fault for case in CLASSES}, set(FAULTS))
        table = (settings.BASE_DIR / 'docs/engineering/build-faults.md').read_text(encoding='utf-8')
        for step in STEPS:
            row = next((line for line in table.splitlines() if line.startswith(f'| `{step}` |')), '')
            self.assertEqual(row.count('|'), len(FAULTS) + 2, f'{step} needs a cell for every fault in docs/engineering/build-faults.md')
