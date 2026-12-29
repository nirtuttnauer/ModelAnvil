"""Whole builds, compared with a recording of everything they saved, asked and started.

These tests say nothing about where the code lives. They replace only what surrounds a build (chat answers, uploads,
training, deploying, the disk), so code can move between files while the recording stays the same. A difference means that
the behavior of a build changed. When that is what you wanted, record it again and read the diff:

    MODELANVIL_RECORD_BUILDS=1 python manage.py test modelanvil.builds.test_recorded_builds
"""
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from unittest.mock import patch
import zlib

from django.conf import settings
from django.db.models.signals import post_save
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.agent_access import tools
from modelanvil.builds import asking, needs, pipeline
from modelanvil.builds.models import ModelBuild
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners import model_spec
from modelanvil.runners.models import Model, ModelVersion, TokenizerVersion, TrainingRun
from modelanvil.runners.training.managed import training_allowance

RECORDING = Path(__file__).with_name('recorded_builds.json')
RECORD = os.environ.get('MODELANVIL_RECORD_BUILDS') == '1'
BULKY = ('examples', 'test_examples', 'test_cases')
SORTER = 'Sort support tickets into billing, bugs and other'
OLD_ORDER = ('write', 'hold_out', 'approve', 'train', 'evaluate', 'package', 'deploy')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


class Models:
    """A teacher, a base model and a trained model that always answer the same way, and a list of what each was asked."""

    def __init__(self, record):
        self.record, self.written, self.trained_knows = record, 0, True
        self.before = lambda model, count: None  # called before every answer; may raise, or act as a person would meanwhile
        self.one_track = False

    def __call__(self, ctx, model, messages, max_tokens, temperature, seed=None, device=None):
        self.record.asked(model, messages, max_tokens, temperature, seed, device)
        self.before(self.record.names.get(model, model), self.record.questions)
        return {'reply': self.answer(self.record.names.get(model, model), messages)}

    def answer(self, model, messages):
        system, user = messages[0]['content'], messages[-1]['content']
        if 'diverse test data' in system:
            return json.dumps([{'name': 'tone', 'values': ['angry', 'calm']}, {'name': 'channel', 'values': ['email', 'chat']}])
        if 'write the one message they send' in system:
            label = re.search(r'correct label is "([^"]+)"', user)
            self.written += 1
            n = self.written
            return f'[{label.group(1) if label else "help"}] case{n} alpha{n} beta{n} gamma{n}'
        if 'careful reviewer' in system:
            label = re.search(r'Message:\n\[([^\]]+)\]', user)
            return f'LABEL: {"bugs" if self.one_track else label.group(1) if label else "pass"}\nREASON: fits'
        if model == 'teacher':
            return 'Sure, here is how.'
        label = re.search(r'^\[([^\]]+)\]', user)
        return label.group(1) if model == 'trained' and self.trained_knows and label else 'not sure'


class Record:
    """What a build did, in order, without what differs between two runs: ids, times and random seeds."""

    def __init__(self):
        self.lines, self.names, self.last, self.questions, self.seed = [], {}, {}, 0, 0
        self.block, self.progress = [], []

    def clean(self, value):
        text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
        for real, name in self.names.items():
            text = text.replace(str(real), f'<{name}>')
        text = re.sub(r'(teacher examples|training rows), build [0-9a-f]{8}-', r'\1, build <id>-', text)
        return json.loads(text)

    def add(self, line):
        self.close()
        self.lines.append(line)

    def write(self, changed):
        """A save after every example would drown the rest, so saves that only move a step along share one line."""
        asked, self.block = self.block, []
        if all(key in (*BULKY, 'result answers', 'result answer_seconds') or (key.startswith('step ') and str(value).startswith('running')) for key, value in changed.items()):
            self.progress.append([self.told(asked), changed])
            return
        self.block = asked
        self.add({'saved': changed})

    def asked(self, model, messages, max_tokens, temperature, seed, device):
        self.questions += 1
        self.block.append((self.names.get(model, model), device or 'default device', max_tokens, temperature,
                           None if seed is None else (seed - self.seed) % 2147483647, digest(self.clean(messages))))

    @staticmethod
    def told(block):
        who = ', '.join(f'{count} to {name} on {device}' for (name, device), count in sorted(Counter(row[:2] for row in block).items()))
        return f'asked {who} [{digest(block)}]' if block else ''

    def close(self):
        if self.progress:
            progress, self.progress = self.progress, []
            self.lines.append({'progress': f'{len(progress)} saves [{digest(progress)}]', 'first': progress[0], 'last': progress[-1]})
        if self.block:
            block, self.block = self.block, []
            self.lines.append(self.told(block))

    def called(self, name, args):
        args = {**args, **({'content': f'{len(args["content"].splitlines())} rows [{digest(args["content"])}]'} if 'content' in args else {})}
        self.add(f'{name} {json.dumps(self.clean(args), sort_keys=True)}')

    def saved(self, build):
        """Only what changed since the save before."""
        now = {'build': f'{build.status} at {build.step}', 'error': build.error, 'training_run': build.training_run, 'finished': bool(build.finished_at),
               'claimed': bool(build.claimed_until), 'approved': bool(build.approved_at), 'teacher': build.teacher_model,
               'test_version': bool(build.test_version_id), 'dataset': bool(build.dataset_revision), 'output_version': bool(build.output_version_id)}
        for step in build.steps:
            now[f'step {step["id"]}'] = (f'{step["state"]}: {step["title"]} | {step["note"]}' + ' (started)' * bool(step['started_at'])
                                         + ' (finished)' * bool(step['finished_at']) + f' (busy {step.get("busy_tries")})' * bool(step.get('paused_at')))
        for field in BULKY:
            rows = getattr(build, field)
            now[field] = f'{len(rows)} [{digest(self.clean(rows))}]' if rows else ''
        for key, value in build.result.items():
            value = self.clean(value)
            if key == 'answer_seconds':
                value = f'{len(value)} answers timed'
            now[f'result {key}'] = value if len(json.dumps(value)) < 300 else f'{len(value)} [{digest(value)}]'
        now = self.clean(now)
        changed = {key: value for key, value in now.items() if self.last.get(key, '') != value and (value or key in self.last)}
        changed.update({key: None for key in self.last if key not in now})
        self.last = now
        if changed:
            self.write(changed)


@override_settings(ALLOWED_HOSTS=['testserver'])
class RecordedBuildTests(TestCase):
    maxDiff = None

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        storage = tempfile.TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.tenant = Tenant.objects.create(name='Recorded', slug='recorded')
        team = Team.all_objects.create(tenant_id=self.tenant.pk, name='Recorded', slug='recorded')
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=team, name='Recorded', slug='recorded')
        secret, hashed = generate_api_key()
        self.key = ApiKey.objects.create(tenant=self.tenant, project=self.project, name='engineer', role=Role.ENGINEER, secret_hash=hashed)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        training_allowance(self.tenant.pk, allow_new=True)
        self.tokenizer = TokenizerVersion.all_objects.create(tenant_id=self.tenant.pk, name='tok', vocabulary_size=16)
        family = Model.all_objects.create(tenant_id=self.tenant.pk, name='family')
        self.base, self.trained = [ModelVersion.all_objects.create(tenant_id=self.tenant.pk, model=family, revision_no=n, tokenizer=self.tokenizer,
                                                                  architecture_ref='llama') for n in (1, 2)]
        self.record = Record()
        self.record.names = {str(self.base.model_version_id): 'base', str(self.trained.model_version_id): 'trained'}
        self.models = Models(self.record)
        self.devices, self.free, self.runs, self.refusals = ['cpu'], 100 * needs.GB, [], []
        real_ok, real_upload = tools.Context.ok, tools.upload_dataset

        def ok(ctx, method, path, *args, **kwargs):
            if path != '/inference/models/':
                return real_ok(ctx, method, path, *args, **kwargs)
            return {'data': [{'id': 'teacher', 'name': 'Big Teacher 3B', 'devices': self.devices},
                             *({'id': id, 'name': name, 'devices': self.devices, 'training_run_id': 'earlier'} for id, name in self.record.names.items())]}

        def upload(ctx, args):
            self.record.called('upload_dataset', args)
            return real_upload(ctx, args)

        stack = ExitStack()
        self.addCleanup(stack.close)
        for change in (
            override_settings(MODELANVIL={**settings.MODELANVIL, 'artifact_backend': 'filesystem', 'artifact_root': storage.name}),
            patch.object(tools.Context, 'ok', ok), patch.object(tools, '_chat', self.models), patch.object(tools, 'upload_dataset', upload),
            patch.object(tools, 'start_fine_tune', self.start_training), patch.object(tools, 'get_training_run', self.training),
            patch.object(tools, 'deploy_model', lambda ctx, args: self.record.called('deploy_model', args) or {}),
            patch.object(needs, '_free', lambda path: (1, self.free)), patch.object(needs, 'teacher_files', lambda *args: 6 * needs.GB),
            patch.object(needs, 'base_model', lambda *args: (270 * 1024**2, True)),
            patch('modelanvil.ops.system_monitor.memory_sample', lambda: {'available_bytes': 64 * needs.GB}),
            patch('time.sleep', lambda seconds: self.record.add(f'waited {seconds} s')),
        ):
            stack.enter_context(change)
        post_save.connect(self.saved, sender=ModelBuild)
        self.addCleanup(post_save.disconnect, self.saved, sender=ModelBuild)

    def saved(self, instance, **kwargs):
        self.record.saved(instance)

    def start_training(self, ctx, args):
        self.record.called('start_fine_tune', {**args, 'dataset_revision': 'dataset'})
        if self.refusals:
            raise self.refusals.pop(0)
        run = TrainingRun.all_objects.create(tenant_id=self.tenant.pk, base_model_version=self.base, tokenizer_version=self.tokenizer,
                                             output_model_version=self.trained, recipe_type='lora_adapter', status='running')
        self.record.names[str(run.run_id)] = f'run {len(self.runs) + 1}'
        self.runs.append([{'status': 'queued'}, {'status': 'running', 'current_step': 3, 'total_steps': 30},
                          {'status': 'completed', 'total_steps': 30, 'latest_loss': 0.4}])
        return {'run': {'run_id': str(run.run_id)}, 'steps': 30}

    def training(self, ctx, args):
        return self.runs[-1].pop(0)

    # What a person does -------------------------------------------------------------------------------------------------

    def start(self, description=SORTER, **extra):
        body = {'spec': {**model_spec.draft(description)['spec'], 'examples': 24}} if 'dataset_revision' not in extra else {'description': description}
        response = self.client.post('/api/v1/model-builds/', {**body, 'teacher_model': 'this_computer', 'deploy': 'if_better', **extra}, format='json')
        self.assertEqual(response.status_code, 201, response.content)
        build = ModelBuild.all_objects.get(build_id=response.json()['build_id'])
        self.record.seed = zlib.crc32(str(build.build_id).encode())
        return build

    def post(self, build, action):
        self.record.add(f'a person: {action}')
        response = self.client.post(f'/api/v1/model-builds/{build.build_id}/{action}/', {}, format='json')
        self.assertEqual(response.status_code, 200, response.content)

    def upload(self, labels):
        lines = ['Ticket,Team', *(f'word{n} item{n} thing{n} place{n} matter{n},{label}' for n, label in enumerate(labels))]
        context = asking.context_for(ModelBuild(agent_key=self.key, project=self.project, host='testserver'))
        return tools.upload_dataset(context, {'name': 'tickets', 'content': '\n'.join(lines), 'format': 'csv', 'test_percent': 0,
                                              'message_column': 'Ticket', 'answer_column': 'Team'})['revision']['id']

    def carry(self, build, until=('completed', 'failed', 'cancelled'), limit=40):
        """What the runner does, one unit of work at a time, until the build ends or has nothing to do."""
        for _ in range(limit):
            worked = pipeline.advance(build.pk)
            build.refresh_from_db()
            self.record.add(f'pass: {"worked" if worked else "nothing done"}')
            if build.status in until or (worked is None and build.status == 'waiting'):
                return build
        self.fail(f'still {build.status} at {build.step}')

    def check(self, name):
        self.record.close()
        lines = self.record.lines
        saved = json.loads(RECORDING.read_text(encoding='utf-8')) if RECORDING.exists() else {}
        if RECORD:
            # One line for each thing that happened, so a diff of the recording reads like a story.
            builds = (f' {json.dumps(key)}: [\n' + ',\n'.join(f'  {json.dumps(line, sort_keys=True, ensure_ascii=False)}' for line in value) + '\n ]'
                      for key, value in sorted({**saved, name: lines}.items()))
            RECORDING.write_text('{\n' + ',\n'.join(builds) + '\n}\n', encoding='utf-8')
            return
        self.assertEqual(lines, saved.get(name), f'The build "{name}" no longer does what was recorded. See the top of this file.')

    # The recorded builds ------------------------------------------------------------------------------------------------

    def test_a_better_model_goes_live_after_a_person_approves(self):
        build = self.carry(self.start())
        self.assertEqual((build.status, build.step), ('waiting', 'approve'))
        self.post(build, 'approve')
        self.assertEqual(self.carry(build).status, 'completed')
        self.check('better')

    def test_no_clear_difference_without_review(self):
        self.models.trained_knows = False
        self.assertEqual(self.carry(self.start(review='skip')).result['evaluation']['outcome'], 'no_clear_difference')
        self.check('no clear difference')

    def test_a_build_that_never_deploys(self):
        self.assertEqual(self.carry(self.start(review='skip', deploy='never')).result['evaluation']['outcome'], 'better')
        self.check('never deploys')

    def test_a_preview(self):
        self.assertIn('preview', self.carry(self.start('Answer customer questions about our return policy', review='skip')).result)
        self.check('preview')

    def test_own_rows_with_nothing_missing(self):
        build = self.carry(self.start(dataset_revision=self.upload(['billing', 'bugs', 'other'] * 60), review='skip'))
        self.assertEqual(build.status, 'completed', build.error)
        self.check('own rows')

    def test_own_rows_with_a_label_that_is_short(self):
        build = self.carry(self.start(dataset_revision=self.upload(['billing', 'bugs'] * 50 + ['other'] * 6), review='skip'))
        self.assertEqual(build.status, 'completed', build.error)
        self.assertTrue(build.examples)
        self.check('own rows filled')

    def test_a_build_in_the_old_order(self):
        build = self.start(review='skip')
        build.steps = [{'id': step, 'title': step, 'state': 'pending', 'note': '', 'started_at': None, 'finished_at': None} for step in OLD_ORDER]
        build.step = 'write'
        build.spec = {key: value for key, value in build.spec.items() if key != 'test_cases'}
        build.save()
        self.assertEqual(self.carry(build).status, 'completed')
        self.check('old order')

    def test_a_busy_computer_a_failed_training_and_a_second_try(self):
        self.refusals = [tools.ToolError('Validation failed.', {'error': {'details': [{'message': 'The selected local device is busy; retry later.'}]}})]
        build = self.start(review='skip')
        while not self.runs:
            pipeline.advance(build.pk)
        self.runs[-1][:] = [{'status': 'failed'}]
        build = self.carry(build)
        self.assertEqual((build.status, build.step), ('failed', 'train'))
        self.post(build, 'resume')
        self.assertEqual(self.carry(build).status, 'completed')
        self.check('busy, failed, resumed')

    def test_a_disk_that_is_full_before_training(self):
        build = self.start(review='skip')
        while build.step != 'train' or not build.dataset_revision:
            pipeline.advance(build.pk)
            build.refresh_from_db()
        self.free = needs.GB
        for _ in range(2):
            self.assertIsNone(pipeline.advance(build.pk))
        self.free = 100 * needs.GB
        self.assertEqual(self.carry(build).status, 'completed')
        self.check('full disk')

    def test_a_gpu_that_refuses_moves_every_answer_to_the_cpu(self):
        self.devices = ['mps:0', 'cpu']
        real = self.models.answer

        def answer(model, messages):
            if model == 'trained' and self.record.block[-1][1] == 'mps:0':
                raise tools.ToolError('The device could not load or generate: out of memory')
            return real(model, messages)
        self.models.answer = answer
        self.assertEqual(self.carry(self.start(review='skip')).status, 'completed')
        self.check('moved to the CPU')

    def test_a_cancel_while_the_teacher_writes(self):
        build = self.start(review='skip')
        self.models.before = lambda model, count: self.post(build, 'cancel') if count == 40 else None
        self.assertEqual(self.carry(build).status, 'cancelled')
        self.check('cancelled')

    def test_a_runner_that_is_stopped_midway_and_another_that_carries_on(self):
        build = self.start(review='skip')

        def stop(model, count):
            if count == 50:
                raise KeyboardInterrupt
        self.models.before = stop
        with self.assertRaises(KeyboardInterrupt):
            self.carry(build)
        self.record.add('the runner was stopped')
        self.assertEqual(self.carry(build).status, 'completed')
        self.check('stopped midway')

    def test_a_teacher_that_gives_every_message_one_label(self):
        self.models.one_track = True
        self.assertEqual(self.carry(self.start(review='skip')).status, 'failed')
        self.check('weak teacher')

    def test_a_failure_nobody_planned_for(self):
        self.refusals = [RuntimeError('boom')]
        with self.assertLogs('modelanvil.builds', 'ERROR'):
            self.assertEqual(self.carry(self.start(review='skip')).status, 'failed')
        self.check('internal error')

    def test_every_kind_of_step_is_recorded(self):
        """A step nobody recorded could change without a test noticing."""
        saved = json.loads(RECORDING.read_text(encoding='utf-8'))
        steps = {key.removeprefix('step ') for lines in saved.values() for line in lines if isinstance(line, dict)
                 for key, value in line.get('saved', {}).items() if key.startswith('step ') and str(value).startswith('done')}
        self.assertEqual(steps, {'test', 'write', 'hold_out', 'approve', 'train', 'evaluate', 'deploy'})  # packaging is always skipped
