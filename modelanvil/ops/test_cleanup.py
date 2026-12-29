"""The clean-up service: every time limit is kept without anyone opening a page."""
from __future__ import annotations

import hashlib
import io
import os
import tempfile
import threading
import uuid
from datetime import datetime, timedelta, timezone as utc
from pathlib import Path
from unittest.mock import patch

import yaml
from django.conf import settings
from django.core.management import call_command
from django.db import DatabaseError, connection, connections
from django.test import SimpleTestCase, TestCase, TransactionTestCase, override_settings, tag
from rest_framework.test import APIClient

from modelanvil.annotation.models import ApplicationFeedback
from modelanvil.artifacts.models import Artifact, TransferSession
from modelanvil.artifacts.storage import LocalArtifactStorage
from modelanvil.core.activation import activation_report
from modelanvil.core.models import ActivationEvent, AuditEvent, CleanupRun, IdempotencyKey, ProjectPrivacyPolicy
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.ops import cleanup
from modelanvil.runners import failure_inbox, model_memory, self_improvement
from modelanvil.runners.models import FailureReport, Model, ModelDeployment, ModelMemoryEntry, ModelVersion, TokenizerVersion

START = datetime(2027, 1, 10, 12, tzinfo=utc.utc)
MARKER = 'MARKER-only-in-expiring-text'
SECOND = timedelta(seconds=1)
KINDS = {kind.name: kind for kind in cleanup.KINDS}


class Workspace:
    """One project with something of every expiring kind, on a clock the test moves."""

    def prepare(self):
        reset_context()
        self.addCleanup(reset_context)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.files = LocalArtifactStorage(folder.name)
        override = override_settings(ALLOWED_HOSTS=['testserver'], MODELANVIL={
            **settings.MODELANVIL, 'artifact_backend': 'filesystem', 'artifact_root': folder.name})
        override.enable()
        self.addCleanup(override.disable)
        self.now = START
        clock = patch('django.utils.timezone.now', side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        self.tenant = Tenant.objects.create(slug='clean', name='Clean')
        self.team = Team.all_objects.create(tenant_id=self.tenant.pk, slug='team', name='Team')
        self.project = self.new_project('one')
        tokenizer = TokenizerVersion.all_objects.create(tenant_id=self.tenant.pk, name='T')
        model = Model.all_objects.create(tenant_id=self.tenant.pk, name='M')
        self.version = ModelVersion.all_objects.create(tenant_id=self.tenant.pk, project=self.project, model=model, tokenizer=tokenizer,
                                                       architecture_ref='fixture', revision_no=1)
        self.deployment = ModelDeployment.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='bot', model_version=self.version)
        secret, hashed = generate_api_key()
        # Expiry of the key is not the subject here.
        ApiKey.objects.create(tenant=self.tenant, role=Role.OWNER, name='Owner', secret_hash=hashed)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))

    def new_project(self, slug, days=None):
        project = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.team, slug=slug, name=slug)
        if days:
            ProjectPrivacyPolicy.all_objects.create(tenant_id=self.tenant.pk, project=project, measurement_retention_days=days)
        return project

    # -- one of each kind, made at START; returns when its limit passes ----------------------------------------
    def failure(self, project=None, **extra):
        project = project or self.project
        row = FailureReport.all_objects.create(**{**dict(
            tenant_id=self.tenant.pk, project=project, deployment=self.deployment, deployment_name='bot', source='app', reason='wrong',
            messages=[{'role': 'user', 'content': MARKER}], reply=MARKER, created_at=START, expires_at=START + timedelta(days=30)), **extra})
        return row, row.expires_at

    def memory(self, project=None):
        row = ModelMemoryEntry.all_objects.create(
            tenant_id=self.tenant.pk, project=project or self.project, deployment=self.deployment, version_uuid=self.version.model_version_id,
            created_at=START, learned={'source': 'self_improvement', 'fix_count': 2, 'reasons': {'wrong': 2},
                                       'fixes': [{'reason': 'wrong', 'question': MARKER, 'bad': MARKER, 'fixed': MARKER}]})
        return row, START + timedelta(days=30)

    def measurement(self, project=None):
        row = ActivationEvent.all_objects.create(tenant_id=self.tenant.pk, project=project or self.project, event_id=uuid.uuid4(),
                                                 session_id=uuid.uuid4(), kind='activity', active_milliseconds=1000, created_at=START)
        return row, START + timedelta(days=30)

    def replay(self, **extra):
        row = IdempotencyKey.all_objects.create(**{**dict(
            tenant_id=self.tenant.pk, key=str(uuid.uuid4()), principal='inference:user:1:1', http_method='POST', path='/x', request_hash='0' * 64,
            response_status=200, response_body={'text': MARKER}, completed_at=START), **extra})
        return row, START + timedelta(days=7)

    def feedback(self):
        row = ApplicationFeedback.all_objects.create(
            tenant_id=self.tenant.pk, project=self.project, receipt_key=uuid.uuid4().hex, request_digest='0' * 64, application=MARKER,
            application_version='1', source_id='s', source_group_id='g', source_group_digest='0' * 64, model_version=self.version,
            rubric=MARKER, verdict='failure', origin_role='development', evaluation_role='development', created_at=START,
            expires_at=START + timedelta(days=30))
        return row, row.expires_at

    def upload(self, name='upload'):
        text = MARKER.encode()
        sha = hashlib.sha256(text).hexdigest()
        artifact = Artifact.all_objects.create(tenant_id=self.tenant.pk, project=self.project, storage_location_id='local', object_key=f'{name}.bin',
                                               sha256=sha, byte_size=len(text), media_type='text/plain')
        row = TransferSession.all_objects.create(tenant_id=self.tenant.pk, artifact=artifact, expires_at=START + timedelta(hours=24))
        key = f'{row.staging_prefix}/parts/00001'
        self.files.put(self.tenant.pk, key, io.BytesIO(text))
        row.part_manifest = {'1': {'object_key': key, 'sha256': sha, 'byte_size': len(text)}}
        row.save()
        return row, START + timedelta(hours=48)

    def partial_file(self):
        path = Path(self.files.root) / str(self.tenant.pk) / 'outputs' / '.upload-abc'
        path.parent.mkdir(parents=True)
        path.write_text(MARKER)
        os.utime(path, (START.timestamp(), START.timestamp()))
        return path, START + timedelta(hours=24)

    def stored_text(self) -> list[str]:
        """Every place the marker is still stored, in any table of the database or any file."""
        found = []
        with connection.cursor() as cursor:
            for table in connection.introspection.table_names():
                cursor.execute(f'SELECT * FROM {connection.ops.quote_name(table)}')
                found += [table for row in cursor.fetchall() if MARKER in repr(row)]
        return found + [path.name for path in Path(self.files.root).rglob('*') if path.is_file() and MARKER in path.read_text()]

    def clean(self, **extra):
        with self.captureOnCommitCallbacks(execute=True):
            return cleanup.run_due(**extra)


class LimitTests(Workspace, TestCase):
    def setUp(self):
        self.prepare()

    def due_again(self):
        CleanupRun.all_objects.update(next_at=self.now)

    def test_each_kind_goes_just_after_its_limit_and_not_just_before(self):
        makers = {'failures': self.failure, 'model_memory': self.memory, 'measurements': self.measurement, 'replays': self.replay,
                  'feedback': self.feedback, 'uploads': self.upload, 'partial_files': self.partial_file}
        elsewhere = {'unused_builds'}  # modelanvil/builds/test_unused.py
        self.assertEqual(set(makers), set(KINDS) - elsewhere, 'a new kind needs its limit tested here')
        for name, make in makers.items():
            with self.subTest(kind=name):
                self.now = START
                _, limit = make()
                before = KINDS[name].find(self.tenant.pk, limit - SECOND, None, 10)
                self.assertEqual(before, [])
                self.now = limit - SECOND
                self.due_again()
                self.clean()
                self.assertEqual(CleanupRun.all_objects.get(kind=name).removed, 0)
                self.now = limit + SECOND
                self.due_again()
                self.clean()
                run = CleanupRun.all_objects.get(kind=name)
                self.assertEqual((run.removed, run.failed, run.error), (1, 0, ''))
                self.assertEqual(self.stored_text(), [])

    def test_each_project_keeps_its_own_period_and_other_data_stays(self):
        short, long = self.new_project('short', days=5), self.new_project('long', days=90)
        rows = {project.slug: self.measurement(project)[0].pk for project in (short, self.project, long)}
        memories = {project.slug: self.memory(project)[0].pk for project in (short, self.project, long)}
        pending, _ = self.replay(response_status=None, response_body=None, completed_at=None)
        other, _ = self.replay(principal='training:user:1')
        for day, gone in ((6, {'short'}), (31, {'short', 'one'}), (91, {'short', 'one', 'long'})):
            self.now = START + timedelta(days=day)
            self.clean()
            self.assertEqual({slug for slug, pk in rows.items() if not ActivationEvent.all_objects.filter(pk=pk).exists()}, gone)
            self.assertEqual({slug for slug, pk in memories.items() if ModelMemoryEntry.all_objects.get(pk=pk).learned.get('text_expired')}, gone)
        self.assertEqual(set(IdempotencyKey.all_objects.values_list('pk', flat=True)), {pending.pk, other.pk})

    def test_model_memory_loses_its_text_and_keeps_its_counts_for_every_deployment(self):
        second = ModelDeployment.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='other', model_version=self.version)
        self.memory()
        row, limit = self.memory()
        ModelMemoryEntry.all_objects.filter(pk=row.pk).update(deployment=second)
        self.now = limit + SECOND
        self.clean()
        self.assertEqual(self.stored_text(), [])
        for entry in ModelMemoryEntry.all_objects.all():
            self.assertEqual(entry.learned, {'source': 'self_improvement', 'fix_count': 2, 'reasons': {'wrong': 2}, 'fixes': [], 'text_expired': True})

    def test_sqlite_overwrites_what_it_deletes(self):
        if connection.vendor != 'sqlite':
            self.skipTest('PostgreSQL clears deleted rows itself, with autovacuum.')
        with connection.cursor() as cursor:
            self.assertEqual(cursor.execute('PRAGMA secure_delete').fetchone(), (1,))

    def test_a_large_backlog_goes_in_small_batches(self):
        for _ in range(7):
            self.failure()
        self.now = START + timedelta(days=31)
        with patch.object(cleanup, 'BATCH', 3), patch.object(cleanup.time, 'sleep') as slept:
            self.clean(pause=0.25)
        self.assertEqual(FailureReport.all_objects.count(), 0)
        self.assertEqual([call.args for call in slept.call_args_list], [(0.25,)] * 3)


class ScheduleTests(Workspace, TestCase):
    def setUp(self):
        self.prepare()

    def test_running_all_day_removes_everything_within_a_day_of_its_limit(self):
        limits = [make()[1] for make in (self.failure, self.memory, self.measurement, self.replay, self.feedback, self.upload)]
        self.partial_file()
        for hour in range(0, 32 * 24):  # a look every hour stands for a look every minute
            self.now = START + timedelta(hours=hour, minutes=1)
            self.clean()
            if hour == 48 + 24:
                self.assertFalse([p for p in Path(self.files.root).rglob('*') if p.is_file()], 'unfinished uploads are gone')
            if hour == 8 * 24:
                self.assertFalse(IdempotencyKey.all_objects.exists())
            if self.now >= max(limits) + timedelta(hours=24):
                break
        self.assertEqual(self.stored_text(), [])

    def test_a_workspace_closed_for_a_month_is_cleaned_after_opening(self):
        self.clean()
        self.failure()
        self.memory()
        self.feedback()
        self.now = START + timedelta(days=31)
        self.assertNotEqual(self.stored_text(), [])
        self.assertEqual(self.clean(), len(KINDS))
        self.assertEqual(self.stored_text(), [])

    def test_it_runs_every_few_hours_and_a_wrong_clock_does_not_stop_it(self):
        self.assertEqual(self.clean(), len(KINDS))
        self.assertEqual(self.clean(), 0)
        self.now += cleanup.INTERVAL
        self.assertEqual(self.clean(), len(KINDS))
        self.now -= timedelta(days=400)  # the clock was a year ahead and is put right
        self.assertEqual(self.clean(), len(KINDS))
        self.assertLess(cleanup.INTERVAL + cleanup.RETRY, timedelta(hours=24))

    def test_one_audit_event_counts_what_went_and_holds_no_text(self):
        self.failure()
        self.failure()
        self.now = START + timedelta(days=31)
        self.clean()
        event = AuditEvent.all_objects.get(resource_type='expired_data')
        self.assertEqual((event.tenant_id, event.actor_kind, event.input_snapshot), (self.tenant.pk, 'system', {'kind': 'failures', 'count': 2}))
        shown = self.client.get('/api/v1/audit/').json()['results']  # the project's page, as it opens
        self.assertEqual([item['resource_type'] for item in shown if item['action'] == 'delete'], ['expired_data'])

    def test_opening_the_inbox_removes_nothing_by_itself(self):
        row, _ = self.failure()
        self.now = START + timedelta(days=31)
        self.assertEqual(self.client.get('/api/v1/failures/').json()['results'], [])
        self.assertTrue(FailureReport.all_objects.filter(pk=row.pk).exists())  # the clean-up service does, and writes it down
        self.clean()
        self.assertFalse(FailureReport.all_objects.exists())
        self.assertTrue(AuditEvent.all_objects.filter(resource_type='expired_data').exists())

    def test_the_command_and_the_background_thread_do_the_same_work(self):
        self.failure()
        self.now = START + timedelta(days=31)
        out = io.StringIO()
        call_command('run_cleanup', stdout=out)
        self.assertEqual(out.getvalue().strip(), f'cleaned={len(KINDS)}')
        self.assertFalse(FailureReport.all_objects.exists())

    def test_the_background_thread_starts_once_waits_first_and_survives_a_bad_pass(self):
        waits, passes, done = [], [], threading.Event()

        def sleep(seconds):
            waits.append(seconds)
            if len(passes) == 2:
                done.set()
                threading.Event().wait()

        def work(**extra):
            passes.append(extra)
            if len(passes) == 1:
                raise DatabaseError(MARKER)
        with patch.object(cleanup, '_started', threading.Lock()), patch.object(cleanup.time, 'sleep', sleep), \
                patch.object(cleanup, 'run_due', work), self.assertLogs(cleanup.logger, 'ERROR') as logs:
            thread = cleanup.start_schedule()
            self.assertIsNone(cleanup.start_schedule())
            self.assertTrue(done.wait(10))
        self.assertTrue(thread.daemon)
        self.assertEqual(waits, [cleanup.POLL_SECONDS] * 3)
        self.assertNotIn(MARKER, ''.join(logs.output))


class TogetherTests(Workspace, TestCase):
    """Two processes, such as two servers or an app and a command, never damage each other's work."""

    def setUp(self):
        self.prepare()
        self.failure()
        self.now = START + timedelta(days=31)

    def during(self, act):
        """Run ``act`` in the middle of a clean-up of the failures."""
        kind = KINDS['failures']

        def remove(ids, now):
            count = kind.remove(ids, now)
            act()
            return count
        self.assertTrue(cleanup.clean(self.tenant.pk, cleanup.Kind('failures', kind.find, remove)))

    def test_a_second_process_leaves_a_run_in_progress_alone(self):
        answers = []
        self.during(lambda: answers.append(cleanup.clean(self.tenant.pk, KINDS['failures'])))
        self.assertEqual(answers, [False])
        self.assertEqual(cleanup.clean(self.tenant.pk, KINDS['failures']), False, 'and does not repeat a finished one')
        self.assertEqual(CleanupRun.all_objects.get().removed, 1)

    def test_a_process_that_died_is_taken_over_after_ten_minutes(self):
        cleanup._claim(self.tenant.pk, KINDS['failures'], self.now)
        self.now += cleanup.CLAIM - SECOND
        self.assertFalse(cleanup.clean(self.tenant.pk, KINDS['failures']))
        self.now += 2 * SECOND
        self.assertTrue(cleanup.clean(self.tenant.pk, KINDS['failures']))
        self.assertFalse(FailureReport.all_objects.exists())

    def test_a_run_that_slept_through_its_claim_stops_without_touching_the_new_one(self):
        def sleep_and_be_replaced():
            self.now += cleanup.CLAIM + SECOND
            self.token = cleanup._claim(self.tenant.pk, KINDS['failures'], self.now)
        self.during(sleep_and_be_replaced)
        run = CleanupRun.all_objects.get()
        self.assertEqual((run.claim, run.finished_at), (self.token, None))

    def test_a_download_that_resumed_keeps_its_parts(self):
        self.now = START
        row, limit = self.upload()
        self.now = limit + SECOND
        ids = KINDS['uploads'].find(self.tenant.pk, self.now, None, 10)
        self.assertEqual(ids, [row.pk])
        TransferSession.all_objects.filter(pk=row.pk).update(state='open', expires_at=self.now + timedelta(days=1))
        self.assertEqual(KINDS['uploads'].remove(ids, self.now), 0)
        self.assertIsNotNone(self.files.open(self.tenant.pk, row.part_manifest['1']['object_key']).close)


class FailureTests(Workspace, TestCase):
    def setUp(self):
        self.prepare()

    def test_one_damaged_item_does_not_keep_the_others_and_the_owner_sees_it(self):
        bad, _ = self.upload('bad')
        TransferSession.all_objects.filter(pk=bad.pk).update(part_manifest={'1': {'object_key': f'../{MARKER}'}})
        good, limit = self.upload('good')
        self.now = limit + SECOND
        with self.assertLogs(cleanup.logger, 'ERROR') as logs:
            self.clean()
        good.refresh_from_db()
        self.assertIsNotNone(good.parts_purged_at)
        self.assertNotIn(MARKER, ''.join(logs.output))
        response = self.client.get('/api/v1/privacy/clean-up/')
        self.assertEqual(response.status_code, 200, response.content)
        rows = {row['kind']: row for row in response.json()['kinds']}
        self.assertEqual({key: rows['uploads'][key] for key in ('state', 'removed', 'failed', 'error')},
                         {'state': 'failed', 'removed': 1, 'failed': 1, 'error': 'ValueError'})
        self.assertEqual(rows['failures']['state'], 'ok')
        self.assertNotIn(MARKER, response.content.decode())
        # It is tried again soon, and the page is clear once it worked.
        TransferSession.all_objects.filter(pk=bad.pk).update(part_manifest={})
        self.now += cleanup.RETRY
        self.assertEqual(self.clean(), 1)
        self.assertEqual({row['state'] for row in self.client.get('/api/v1/privacy/clean-up/').json()['kinds']}, {'ok'})

    def test_a_database_that_refuses_a_batch_is_recorded_and_nothing_else_stops(self):
        self.failure()
        self.memory()
        self.now = START + timedelta(days=31)
        with patch.object(cleanup, 'KINDS', tuple(
                cleanup.Kind(k.name, k.find, lambda ids, now: (_ for _ in ()).throw(DatabaseError(MARKER))) if k.name == 'failures' else k
                for k in cleanup.KINDS)), self.assertLogs(cleanup.logger, 'ERROR') as logs:
            self.clean()
        self.assertNotIn(MARKER, ''.join(logs.output))
        self.assertEqual(CleanupRun.all_objects.get(kind='failures').error, 'DatabaseError')
        self.assertTrue(ModelMemoryEntry.all_objects.get().learned['text_expired'])

    def test_feedback_files_that_could_not_be_deleted_count_as_a_failed_run(self):
        row, _ = self.feedback()
        ApplicationFeedback.all_objects.filter(pk=row.pk).update(cleanup_pending=True, deleted_at=START)
        with patch('modelanvil.annotation.feedback.cleanup_files'), self.assertLogs(cleanup.logger, 'ERROR'):
            self.clean()
        self.assertEqual(CleanupRun.all_objects.get(kind='feedback').error, 'Incomplete')

    def test_the_page_says_waiting_first_and_late_when_nothing_runs(self):
        def states():
            return {row['state'] for row in self.client.get('/api/v1/privacy/clean-up/').json()['kinds']}
        self.assertEqual(states(), {'waiting'})
        self.clean()
        self.assertEqual(states(), {'ok'})
        self.now += cleanup.LATE + SECOND
        self.assertEqual(states(), {'late'})

    def test_another_workspace_sees_only_its_own_runs(self):
        self.clean()
        other = Tenant.objects.create(slug='other', name='Other')
        self.assertEqual({row['state'] for row in cleanup.status(other.pk)}, {'waiting'})


class HiddenAtOnceTests(Workspace, TestCase):
    """Expired data is unavailable from its limit on, with no clean-up having run."""

    def setUp(self):
        self.prepare()

    def tearDown(self):
        self.assertFalse(CleanupRun.all_objects.exists(), 'no clean-up ran in these tests')

    def test_failures_leave_lists_details_decisions_and_training(self):
        row, limit = self.failure()
        path = f'/api/v1/failures/{row.failure_id}/'
        self.now = limit - SECOND
        self.assertEqual(self.client.get(path).json()['reply'], MARKER)
        FailureReport.all_objects.filter(pk=row.pk).update(status='trained')
        self.assertEqual(len(self_improvement.pending_fixes(self.deployment)), 1)
        FailureReport.all_objects.filter(pk=row.pk).update(status='new')
        self.now = limit
        self.assertEqual(self.client.get(path).status_code, 404)
        self.assertEqual(self.client.post(f'{path}train/', {'reply': 'Better'}, format='json').status_code, 404)
        self.assertEqual(self.client.post(f'{path}test/', {'new_set_name': 'S'}, format='json').status_code, 404)
        self.assertEqual(failure_inbox.summary(self.project)['counts']['new'], 0)
        with self.assertRaisesMessage(failure_inbox.InboxError, 'passed its time limit'):
            failure_inbox.train(row, actor='x', reply='Better', max_examples=10)  # it expired while the page was open
        FailureReport.all_objects.filter(pk=row.pk).update(status='trained')
        self.assertEqual(self_improvement.pending_fixes(self.deployment), [])
        class Cycle:
            failure_ids = [str(row.failure_id)]
        self.assertEqual(model_memory._fixes(Cycle)['fixes'], [])

    def test_model_memory_shows_counts_without_text(self):
        _, limit = self.memory()
        self.now = limit
        self.assertEqual(model_memory.summary(self.deployment)['entries'][0]['learned']['fixes'][0]['bad'], MARKER)
        self.now = limit + SECOND
        summary = model_memory.summary(self.deployment)
        self.assertEqual((summary['entries'][0]['learned']['fixes'], summary['entries'][0]['learned']['text_expired'], summary['fixes']), ([], True, 2))
        self.assertIn(MARKER, repr(ModelMemoryEntry.all_objects.get().learned))

    def test_measurements_leave_the_report(self):
        _, limit = self.measurement()
        week = START.date()
        self.assertEqual(activation_report(self.tenant.pk, self.project, week)['reported_active_seconds'], 1)
        self.now = limit + SECOND
        self.assertEqual(activation_report(self.tenant.pk, self.project, week)['reported_active_seconds'], 0)

    def test_a_saved_answer_is_not_replayed(self):
        from types import SimpleNamespace

        from modelanvil.core.tenancy import set_active_project, set_active_tenant
        from modelanvil.runners.inference_replay import reserve
        set_active_tenant(self.tenant.pk)
        set_active_project(self.project.pk)
        request = SimpleNamespace(headers={'Idempotency-Key': 'k'}, user=SimpleNamespace(pk=1), method='POST', path='/x')
        record, replayed = reserve(request, {}, 'm')
        self.assertFalse(replayed)
        IdempotencyKey.all_objects.filter(pk=record.pk).update(response_status=200, response_body={'text': MARKER}, completed_at=START)
        self.now = START + timedelta(days=7)
        self.assertTrue(reserve(request, {}, 'm')[1])
        self.now += SECOND
        self.assertFalse(reserve(request, {}, 'm')[1])

    def test_application_feedback_is_blank_and_closed_to_training(self):
        row, limit = self.feedback()
        path = f'/api/v1/application-feedback/{row.feedback_id}/'
        self.assertIn(MARKER, self.client.get(path).content.decode())
        self.now = limit
        self.assertNotIn(MARKER, self.client.get(path).content.decode())
        from modelanvil.annotation.feedback import require_live
        with self.assertRaisesMessage(ValueError, 'expired'):
            require_live(row)

    def test_a_shorter_period_applies_to_what_is_already_stored(self):
        self.failure()
        self.memory()
        body = {'offline': False, 'acquisition_origins': [], 'measurement_retention_days': 5}
        self.assertEqual(self.client.put('/api/v1/privacy/', body, format='json').status_code, 200)
        self.now = START + timedelta(days=5, seconds=1)
        self.assertEqual(self.client.get('/api/v1/failures/').json()['results'], [])
        self.assertTrue(model_memory.summary(self.deployment)['entries'][0]['learned']['text_expired'])
        body['measurement_retention_days'] = 60
        self.client.put('/api/v1/privacy/', body, format='json')
        self.assertEqual(self.client.get('/api/v1/failures/').json()['results'], [], 'a longer period never brings anything back')


class ServerSetupTests(SimpleTestCase):
    def test_every_server_setup_runs_the_clean_up_with_the_stored_files(self):
        root = Path(settings.BASE_DIR)
        for name in ('compose.yaml', 'deploy/selfhost/compose.yaml', 'deploy/production/compose.yaml'):
            with self.subTest(setup=name):
                services = yaml.safe_load((root / name).read_text())['services']
                service = services['cleanup']
                self.assertEqual(service['command'], ['python', 'manage.py', 'run_cleanup', '--loop'])
                self.assertEqual(service['restart'], 'unless-stopped')
                for key, value in services['api']['environment'].items():
                    if 'ARTIFACT' in key or 'S3' in key or 'DATABASE' in key:
                        self.assertEqual(service['environment'][key], value, key)


@tag('pg')
class PostgreSQLCleanupTests(Workspace, TransactionTestCase):
    def test_two_servers_at_once_do_every_piece_of_work_once(self):
        self.prepare()
        for _ in range(40):
            self.failure()
            self.memory()
        self.feedback()
        self.upload()
        self.now = START + timedelta(days=31)
        ran, barrier = [], threading.Barrier(4)

        def server():
            barrier.wait()
            try:
                ran.append(cleanup.run_due())
            finally:
                connections.close_all()
        with patch.object(cleanup, 'BATCH', 5):
            threads = [threading.Thread(target=server) for _ in range(4)]
            [thread.start() for thread in threads]
            [thread.join(60) for thread in threads]
        self.assertEqual(sum(ran), len(KINDS))
        self.assertEqual({(run.kind, run.failed) for run in CleanupRun.all_objects.all()}, {(name, 0) for name in KINDS})
        self.assertEqual({run.kind: run.removed for run in CleanupRun.all_objects.filter(removed__gt=0)},
                         {'failures': 40, 'model_memory': 40, 'feedback': 1, 'uploads': 1})
        self.assertEqual(self.stored_text(), [])
