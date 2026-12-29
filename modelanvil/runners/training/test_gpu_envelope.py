"""The training length limit comes from a measurement on the same kind of GPU, and from nothing else."""
import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase

from modelanvil.builds import own_data, teacher
from modelanvil.runners import model_spec
from modelanvil.runners.models import LocalTrainingHost
from modelanvil.runners.training import gpu_envelope, managed
from modelanvil.runners.training import hf_runtime as gpu

GIB = 1024**3


def length(tokens, peak, **changes):
    return {'tokens': tokens, 'runs': 3, 'failures': 0, 'recovery': 'saved_file_reload', 'peak_bytes': int(peak * GIB), **changes}


def report(small=None, large=None, **changes):
    return {'profile': gpu_envelope.PROFILE, 'backend': 'mps', 'packages': dict(gpu.PACKAGES), 'models': {
        '135m': {'weights_sha256': gpu.GUIDED_FILE_HASHES['model.safetensors'], 'lengths': small or [length(128, 3), length(256, 3.2), length(512, 4)]},
        '1.7b': {'weights_sha256': gpu.LARGE_GUIDED_FILE_HASHES['model.safetensors'], 'lengths': large or [length(128, 9), length(512, 10), length(1024, 14)]}},
        **changes}


class Installed:
    """Use this report, or none, as the one that ships with the app."""
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        self.folder = tempfile.TemporaryDirectory()
        path = Path(self.folder.name) / 'report.json'
        if self.value is not None:
            path.write_text(self.value if isinstance(self.value, str) else json.dumps(self.value))
        self.patch = patch.object(gpu_envelope, 'REPORT_PATH', path)
        self.patch.start()
        gpu_envelope._committed.cache_clear()

    def __exit__(self, *_):
        self.patch.stop()
        gpu_envelope._committed.cache_clear()
        self.folder.cleanup()


def limit(large=False, backend='mps', memory=64):
    return gpu.sequence_limit(gpu.LARGE_GUIDED_SOURCE if large else gpu.GUIDED_SOURCE, backend=backend, memory_bytes=memory * GIB)


class EnvelopeTests(SimpleTestCase):
    def test_the_limit_is_the_longest_length_that_passed_and_fits_this_computer(self):
        with Installed(report()):
            self.assertEqual((limit(), limit(large=True)), (512, 1024))
            self.assertEqual(limit(memory=8), 256)  # half of 8 GiB covers 3.2 GiB and a quarter on top, not 4 GiB
            self.assertEqual(limit(large=True, memory=32), 512)
            self.assertEqual(limit(memory=0), 128)

    def test_a_measurement_counts_only_for_the_gpu_it_ran_on(self):
        with Installed(report()):
            for backend in ('cuda', 'cpu', ''):
                self.assertEqual(limit(backend=backend), 128)

    def test_a_missing_or_altered_report_leaves_the_old_limit(self):
        other_weights = copy.deepcopy(report())
        other_weights['models']['135m']['weights_sha256'] = '0' * 64
        with Installed(None):
            self.assertEqual(limit(), 128)
            self.assertIn('No measurement', gpu_envelope.status()['reason'])
        for value in ('{', '[]', report(profile='other'), report(packages={'torch': '1'}), report(backend='abacus'), report(models={}), other_weights,
                      report(small=[length(4096, 1)]), report(small=[length(512, 0)])):
            with self.subTest(value=str(value)[:60]), self.assertLogs(gpu_envelope.logger, 'WARNING'), Installed(value):
                self.assertEqual((limit(), limit(large=True)), (128, 128))

    def test_lengths_after_a_failed_one_do_not_count(self):
        for broken in ({'runs': 2}, {'failures': 1}, {'recovery': None}):
            with self.subTest(broken=broken), Installed(report(small=[length(128, 3), length(256, 3), length(512, 4, **broken), length(1024, 5)])):
                self.assertEqual(limit(), 256)

    def test_memory_is_asked_for_by_the_longest_example(self):
        with Installed(report()):
            need = [gpu_envelope.memory_for(tokens, large=False, backend='mps') for tokens in (90, 128, 129, 256, 300)]
        self.assertEqual([round(value / GIB, 3) for value in need], [0, 0, 4, 4, 5])

    def test_the_measuring_script_writes_what_this_module_reads(self):
        source = (Path(__file__).resolve().parents[3] / 'scripts/measure_guided_length.py').read_text()
        self.assertIn(f"'profile': '{gpu_envelope.PROFILE}'", source)
        self.assertIn(f"'recovery': '{gpu_envelope.RECOVERY}'", source)


class OneLimitEverywhereTests(TestCase):
    def setUp(self):
        LocalTrainingHost.objects.create(name='local', device='mps:0', memory_bytes=64 * GIB)

    def test_builds_the_plan_and_the_options_use_the_measured_limit(self):
        with Installed(report()):
            self.assertEqual(managed.guided_limit(), 1024)
            self.assertEqual(model_spec.guided_base()['tokens'], 1024)
        with Installed(None):
            self.assertEqual(managed.guided_limit(), 128)

    def test_the_same_tokens_fit_or_not_whatever_the_language(self):
        tokenizer = SimpleNamespace(chat_template=None)
        with patch('modelanvil.data.training_import.tokenize_blocks', side_effect=lambda blocks, _: ('', [0] * len(blocks[0]['text'].split()), [])):
            fits, measured = own_data.length_check(tokenizer, 'Hebrew', 512)
            self.assertTrue(measured)
            for word in ('word', 'מילה'):
                self.assertEqual([fits({'input': ' '.join([word] * n), 'answer': 'a'}) for n in (512, 513)], [True, False])

    def test_the_teacher_gets_a_second_try_when_a_message_is_too_long(self):
        brief = {'mode': 'label', 'task': 'Sort tickets', 'rules': '', 'labels': ['billing', 'bugs', 'other'], 'language': 'English', 'count': 12}
        from modelanvil.builds.tests import fake_chat
        asked = []
        chat = fake_chat()

        def listening(messages, *args):
            asked.append(messages[-1]['content'])
            return chat(messages, *args)
        rejected = teacher.write_examples(brief, listening, fits=lambda row: False)['examples']
        self.assertTrue(all(e['status'] != 'verified' for e in rejected))
        self.assertTrue(any('It is too long' in text for text in asked))


class DesktopCopyTests(SimpleTestCase):
    def test_the_desktop_app_carries_the_measurement_once_there_is_one(self):
        root = Path(gpu_envelope.__file__).resolve().parents[3]
        folder = gpu_envelope.REPORT_PATH.parent
        listed = f"'{folder.relative_to(root).as_posix()}'" in (root / 'desktop/scripts/prepare_backend.py').read_text()
        self.assertEqual(listed, folder.exists(), 'List the folder in APP_PATHS exactly when it exists: a missing one stops the desktop build.')
