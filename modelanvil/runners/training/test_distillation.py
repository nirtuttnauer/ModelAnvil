import math
import uuid
from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase, override_settings

from modelanvil.runners.training import cpu_hf_runtime, distillation, hf_runtime, registry

SMALL = {'vocab_size': 49152, 'hidden_size': 576, 'num_hidden_layers': 30}
LARGE = {'vocab_size': 49152, 'hidden_size': 2048, 'num_hidden_layers': 24}
SOURCES = (hf_runtime.SOURCE, hf_runtime.GUIDED_SOURCE, hf_runtime.LARGE_GUIDED_SOURCE)


@override_settings(MODELANVIL_EXPERIMENTAL_DISTILLATION=True)
class DistillationSpecTests(SimpleTestCase):
    def test_defaults_and_ranges(self):
        self.assertIsNone(distillation.validate_spec(None))
        self.assertIsNone(distillation.validate_spec({}))
        self.assertEqual(distillation.validate_spec({'teacher_model_version': 7}),
                         {'teacher_model_version': 7, 'temperature': 2.0, 'alpha': 0.5})
        self.assertEqual(distillation.validate_spec({'teacher_model_version': 7, 'temperature': 4, 'alpha': 0.9})['temperature'], 4.0)
        for bad, message in [({'temperature': 2}, 'teacher'), ({'teacher_model_version': '7'}, 'teacher'),
                             ({'teacher_model_version': 7, 'temperature': 0.5}, 'temperature'),
                             ({'teacher_model_version': 7, 'temperature': float('nan')}, 'temperature'),
                             ({'teacher_model_version': 7, 'alpha': 1.5}, 'alpha'),
                             ({'teacher_model_version': 7, 'alpha': True}, 'alpha'),
                             ({'teacher_model_version': 7, 'alpha': 0}, 'turn distillation off'),
                             ({'teacher_model_version': 7, 'beta': 1}, 'Unsupported')]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, message):
                distillation.validate_spec(bad)

    def test_pair_rules(self):
        ok = dict(student_source=hf_runtime.GUIDED_SOURCE, teacher_source=hf_runtime.LARGE_GUIDED_SOURCE,
                  student_config=SMALL, teacher_config=LARGE, recipe_type='full_sft', sources=SOURCES)
        distillation.check_pair(**ok)
        distillation.check_pair(**{**ok, 'student_source': hf_runtime.SOURCE, 'recipe_type': 'lora_adapter'})
        for change, message in [({'recipe_type': 'continued_pretraining'}, 'continued pretraining'),
                                ({'student_source': hf_runtime.LARGE_GUIDED_SOURCE}, '135M student'),
                                ({'teacher_source': hf_runtime.GUIDED_SOURCE}, '1.7B Instruct'),
                                ({'teacher_config': {**LARGE, 'vocab_size': 32000}}, 'vocabulary'),
                                ({'teacher_config': SMALL}, 'bigger')]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                distillation.check_pair(**{**ok, **change})


class ReferenceLossTests(SimpleTestCase):
    def test_identical_teacher_leaves_only_cross_entropy(self):
        logits = [[2.0, 0.0, -1.0], [0.5, 0.5, 0.0], [0.0, 1.0, 3.0]]
        out = distillation.kd_loss_reference(logits, logits, [-100, 1, 2], temperature=2.0, alpha=0.5)
        self.assertAlmostEqual(out['kd'], 0.0, places=12)
        expected_ce = -(distillation._log_softmax(logits[0], 1)[1] + distillation._log_softmax(logits[1], 1)[2]) / 2
        self.assertAlmostEqual(out['ce'], expected_ce)
        self.assertAlmostEqual(out['loss'], 0.5 * expected_ce)
        self.assertEqual(out['tokens'], 2)

    def test_kl_is_positive_scaled_by_t_squared_and_masked(self):
        student = [[0.0, 0.0], [0.0, 0.0]]
        teacher = [[3.0, 0.0], [0.0, 0.0]]
        one = distillation.kd_loss_reference(student, teacher, [-100, 0], temperature=1.0, alpha=1.0)
        p = math.exp(3) / (math.exp(3) + 1)
        self.assertAlmostEqual(one['kd'], p * math.log(2 * p) + (1 - p) * math.log(2 * (1 - p)))
        self.assertAlmostEqual(one['loss'], one['kd'])
        hot = distillation.kd_loss_reference(student, teacher, [-100, 0], temperature=3.0, alpha=1.0)
        q = math.exp(1) / (math.exp(1) + 1)
        self.assertAlmostEqual(hot['kd'], 9 * (q * math.log(2 * q) + (1 - q) * math.log(2 * (1 - q))))
        with self.assertRaisesRegex(ValueError, 'no trained tokens'):
            distillation.kd_loss_reference(student, teacher, [-100, -100])


@override_settings(MODELANVIL_EXPERIMENTAL_DISTILLATION=True)
class RuntimeWiringTests(SimpleTestCase):
    def test_registry_passes_only_distillation_to_the_gpu_profile(self):
        base = SimpleNamespace(architecture_ref=hf_runtime.RUNTIME_ID)
        with patch.object(hf_runtime, 'resolve_inputs', return_value='resolved') as resolved:
            self.assertEqual(registry.resolve_inputs(base=base, hyperparameters={'distillation': {'teacher_model_version': 3}}), 'resolved')
            self.assertEqual(resolved.call_args.kwargs['distillation'], {'teacher_model_version': 3, 'temperature': 2.0, 'alpha': 0.5})
            registry.resolve_inputs(base=base, hyperparameters={})
            self.assertNotIn('distillation', resolved.call_args.kwargs)
        with self.assertRaisesRegex(ValueError, 'does not expose custom'):
            registry.resolve_inputs(base=base, hyperparameters={'distillation': {'teacher_model_version': 3}, 'learning_rate': 1e-4})
        with self.assertRaisesRegex(ValueError, 'does not expose custom'):
            registry.resolve_inputs(base=SimpleNamespace(architecture_ref=cpu_hf_runtime.RUNTIME_ID),
                hyperparameters={'distillation': {'teacher_model_version': 3}})

    def test_teacher_must_be_the_exact_large_snapshot_on_a_big_gpu_worker(self):
        tenant, project = uuid.uuid4(), uuid.uuid4()
        teacher = SimpleNamespace(model_version_id=uuid.uuid4(), architecture_ref=hf_runtime.RUNTIME_ID, artifact_manifest_id=str(uuid.uuid4()),
                                  metadata={'source': hf_runtime.LARGE_GUIDED_SOURCE, 'snapshot_manifest': {'sha256': 'a' * 64, 'byte_size': 10}})
        files = {name: {'artifact_id': str(uuid.uuid4()), 'sha256': sha, 'byte_size': 3_400_000_000 if name == 'model.safetensors' else 100}
                 for name, sha in hf_runtime.LARGE_GUIDED_FILE_HASHES.items()}
        bundle = {'source': hf_runtime.LARGE_GUIDED_SOURCE, 'files': files}
        worker = SimpleNamespace(capabilities={'memory_bytes': 32 * 1024**3, 'gpu_backend': 'mps'})
        spec = {'teacher_model_version': 5, 'temperature': 2.0, 'alpha': 0.5}

        class Directory:
            def __truediv__(self, _name):
                return SimpleNamespace(read_text=lambda: __import__('json').dumps(LARGE))

        def staged(*_args):
            import contextlib
            return contextlib.nullcontext(Directory())

        def resolve(**changes):
            raw = __import__('json').dumps(changes.get('bundle', bundle)).encode()
            query = SimpleNamespace(first=lambda: changes.get('teacher', teacher))
            with patch('modelanvil.runners.models.ModelVersion.all_objects') as objects, \
                    patch.object(hf_runtime, 'check_resource_access', return_value=True), \
                    patch.object(hf_runtime, '_artifact', return_value=SimpleNamespace(artifact_id=uuid.uuid4())), \
                    patch.object(hf_runtime, 'read_artifact', return_value=raw), \
                    patch.object(hf_runtime, 'staged_files', side_effect=staged):
                objects.filter.return_value = query
                return hf_runtime._resolve_teacher(spec, student_source=hf_runtime.GUIDED_SOURCE, student_config=SMALL,
                    recipe_type=changes.get('recipe_type', 'full_sft'), worker=changes.get('worker', worker), tenant=tenant, project=project)

        got, pins = resolve()
        self.assertEqual(got['files'], bundle['files'])
        self.assertEqual(pins['method'], distillation.METHOD)
        self.assertEqual((pins['temperature'], pins['alpha'], pins['teacher_precision']), (2.0, 0.5, 'fp16'))
        self.assertEqual(pins['teacher_id'], str(teacher.model_version_id))
        tampered = {**bundle, 'files': {**files, 'model.safetensors': {**files['model.safetensors'], 'sha256': 'b' * 64}}}
        small_box = SimpleNamespace(capabilities={'memory_bytes': 8 * 1024**3, 'gpu_backend': 'cuda'})
        for changes, message in [({'bundle': tampered}, 'exact immutable'),
                                 ({'teacher': None}, 'unavailable'),
                                 ({'teacher': SimpleNamespace(**{**teacher.__dict__, 'architecture_ref': 'other'})}, '1.7B Instruct'),
                                 ({'worker': small_box}, '16 GiB'),
                                 ({'recipe_type': 'continued_pretraining'}, 'continued pretraining')]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                resolve(**changes)

    def test_roles_come_from_the_pinned_source(self):
        def version(source, **metadata):
            return SimpleNamespace(architecture_ref=hf_runtime.RUNTIME_ID, state='draft', metadata={'source': source, **metadata})
        self.assertEqual(distillation.distillation_role(version(hf_runtime.LARGE_GUIDED_SOURCE)), 'teacher')
        self.assertEqual(distillation.distillation_role(version(hf_runtime.GUIDED_SOURCE)), 'student')
        self.assertEqual(distillation.distillation_role(version(hf_runtime.SOURCE)), 'student')
        self.assertIsNone(distillation.distillation_role(version(hf_runtime.LARGE_GUIDED_SOURCE, source_run_id='x')))
        self.assertIsNone(distillation.distillation_role(SimpleNamespace(architecture_ref='other', state='draft', metadata={})))


class FlagTests(SimpleTestCase):
    def test_off_by_default(self):
        with self.assertRaisesRegex(ValueError, 'MODELANVIL_EXPERIMENTAL_DISTILLATION'):
            distillation.validate_spec({'teacher_model_version': 7})
        self.assertIsNone(distillation.validate_spec(None))
        version = SimpleNamespace(architecture_ref=hf_runtime.RUNTIME_ID, state='draft', metadata={'source': hf_runtime.LARGE_GUIDED_SOURCE})
        self.assertIsNone(distillation.distillation_role(version))
