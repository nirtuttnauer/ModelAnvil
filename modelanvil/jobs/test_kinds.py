"""Every kind of job settles its own record on every way a job can end."""
import ast
from datetime import timedelta
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from django.conf import settings
from django.test import SimpleTestCase, TestCase
from django.utils import timezone

from modelanvil.identity.models import Project, Team, Tenant
from modelanvil.jobs import kinds
from modelanvil.jobs.models import (
    LEASE_RECONCILE_MAX_FAILURES,
    Job,
    JobAttempt,
    Worker,
    WorkerPool,
    claim_job,
    commit_result,
    reconcile_expired_leases,
)
from modelanvil.ops.workspace_backup.settle import stop_jobs


class JobKindCase(TestCase):
    def setUp(self):
        self.tenant = Tenant.objects.create(slug='kinds', name='Kinds')
        self.pool = WorkerPool.objects.create(tenant_id=self.tenant.tenant_id, name='cpu')

    def running(self, kind, *, max_attempts=1, desired_action=Job.DesiredAction.RUN):
        worker = Worker.objects.create(tenant_id=self.tenant.tenant_id, pool=self.pool, name=f'w{Worker.objects.count()}', slots=1)
        job = Job.objects.create(tenant_id=self.tenant.tenant_id, pool=self.pool, name=kind, max_attempts=max_attempts)
        claim = claim_job(worker, job)
        # Claims of real kinds need their own record; what is tested here is only how they end.
        Job.objects.filter(pk=job.pk).update(payload={'type': kind}, desired_action=desired_action)
        job.refresh_from_db()
        return job, JobAttempt.objects.get(attempt_id=claim['attempt_id']), claim['fencing_token']

    def expire(self, attempt, **changes):
        JobAttempt.objects.filter(pk=attempt.pk).update(lease_expires_at=timezone.now() - timedelta(seconds=1), **changes)

    def finalizer(self, kind, **answer):
        return patch(kinds.JOB_KINDS[kind].finalizer.replace(':', '.'), **answer)

    def status(self, job):
        return Job.objects.get(pk=job.pk).status


class EveryEndingTests(JobKindCase):
    def test_reported_result(self):
        for kind in kinds.JOB_KINDS:
            with self.subTest(kind):
                job, attempt, token = self.running(kind)
                with self.finalizer(kind, return_value='succeeded') as finalize:
                    self.assertTrue(commit_result(attempt, token, JobAttempt.Status.SUCCEEDED))
                self.assertEqual([call.args[1] for call in finalize.call_args_list], ['succeeded'])
                self.assertEqual(self.status(job), 'succeeded')

    def test_worker_lost_on_its_last_attempt(self):
        for kind in kinds.JOB_KINDS:
            with self.subTest(kind):
                job, attempt, _ = self.running(kind)
                self.expire(attempt)
                with self.finalizer(kind, return_value='failed') as finalize:
                    self.assertEqual(reconcile_expired_leases(), 1)
                self.assertEqual([call.args[1] for call in finalize.call_args_list], ['failed'])
                self.assertEqual(self.status(job), 'failed')

    def test_worker_lost_while_cancelling(self):
        for kind in kinds.JOB_KINDS:
            with self.subTest(kind):
                _, attempt, _ = self.running(kind, desired_action=Job.DesiredAction.CANCEL)
                self.expire(attempt)
                with self.finalizer(kind, return_value='interrupted') as finalize:
                    self.assertEqual(reconcile_expired_leases(), 1)
                self.assertEqual([call.args[1] for call in finalize.call_args_list], ['interrupted'])

    def test_reconciliation_that_gives_up(self):
        for kind in kinds.JOB_KINDS:
            with self.subTest(kind):
                job, attempt, _ = self.running(kind)
                self.expire(attempt, reconcile_failures=LEASE_RECONCILE_MAX_FAILURES - 1)
                with self.finalizer(kind, side_effect=[RuntimeError('disk error'), 'failed']) as finalize, \
                        self.assertLogs('modelanvil.jobs.models', level='ERROR'):
                    self.assertEqual(reconcile_expired_leases(), 0)
                self.assertEqual(finalize.call_count, 2)
                self.assertEqual(finalize.call_args.args[1], 'failed')
                self.assertEqual(self.status(job), 'failed')

    def test_restored_backup(self):
        for kind in kinds.JOB_KINDS:
            with self.subTest(kind):
                job, _, _ = self.running(kind)
                with self.finalizer(kind, return_value='failed') as finalize:
                    stop_jobs()
                self.assertEqual([call.args[1] for call in finalize.call_args_list], ['failed'])
                self.assertEqual(self.status(job), 'failed')


class KindRuleTests(JobKindCase):
    def test_only_kinds_that_ask_hear_about_a_requeue(self):
        for kind, rules in kinds.JOB_KINDS.items():
            with self.subTest(kind):
                job, attempt, _ = self.running(kind, max_attempts=2)
                self.expire(attempt)
                with self.finalizer(kind, return_value='queued') as finalize:
                    self.assertEqual(reconcile_expired_leases(), 1)
                self.assertEqual(finalize.called, rules.sees_requeue)
                self.assertEqual(self.status(job), 'queued')

    def test_only_kinds_that_decide_can_refuse_a_success(self):
        for kind, rules in kinds.JOB_KINDS.items():
            with self.subTest(kind):
                job, attempt, token = self.running(kind)
                with self.finalizer(kind, return_value='failed'):
                    self.assertTrue(commit_result(attempt, token, JobAttempt.Status.SUCCEEDED))
                expected = 'failed' if rules.decides_status else 'succeeded'
                self.assertEqual(self.status(job), expected)
                attempt.refresh_from_db()
                self.assertEqual(attempt.status, expected)

    def test_a_result_after_a_cancel_request(self):
        for kind, rules in kinds.JOB_KINDS.items():
            with self.subTest(kind):
                _, attempt, token = self.running(kind, desired_action=Job.DesiredAction.CANCEL)
                with self.finalizer(kind, side_effect=lambda job, status: status) as finalize:
                    self.assertTrue(commit_result(attempt, token, JobAttempt.Status.SUCCEEDED))
                self.assertEqual(finalize.call_args.args[1], 'cancelled' if rules.cancel_wins else 'succeeded')

    def test_an_answer_that_is_no_status_is_refused(self):
        _, attempt, token = self.running('qualified_training')
        with self.finalizer('qualified_training', return_value='done'), self.assertRaisesMessage(ValueError, 'invalid durable status'):
            commit_result(attempt, token, JobAttempt.Status.SUCCEEDED)

    def test_a_plain_job_needs_no_kind(self):
        for payload in ({}, {'type': 'something_else'}, {'type': ['list']}, ['not a dict']):
            with self.subTest(payload=payload):
                job, attempt, token = self.running('plain')
                Job.objects.filter(pk=job.pk).update(payload=payload)
                self.assertTrue(commit_result(attempt, token, JobAttempt.Status.SUCCEEDED))
                self.assertEqual(self.status(job), 'succeeded')


class LostImportTests(JobKindCase):
    def test_an_import_ends_when_its_worker_is_lost(self):
        from modelanvil.runners.models import ModelImport
        team = Team.objects.create(tenant_id=self.tenant.tenant_id, slug='t', name='T')
        project = Project.objects.create(tenant_id=self.tenant.tenant_id, team=team, slug='p', name='P')
        for action, expected in ((Job.DesiredAction.RUN, 'failed'), (Job.DesiredAction.CANCEL, 'cancelled')):
            with self.subTest(expected):
                job, attempt, _ = self.running('model_import', desired_action=action)
                item = ModelImport.all_objects.create(tenant_id=self.tenant.tenant_id, project=project, name='m', repo_id='a/b',
                    revision='0' * 40, license_expression='MIT', job=job, status='running', input_digest='x', idempotency_key=expected)
                self.expire(attempt)
                self.assertEqual(reconcile_expired_leases(), 1)
                item.refresh_from_db()
                self.assertEqual(item.status, expected)


class RegistryIsCompleteTests(SimpleTestCase):
    """A new kind of job can't be queued without saying how it ends."""

    @staticmethod
    def created_kinds(path):
        """The payload types of every ``Job...create(...)`` in one file; None for one this test can't read."""
        tree = ast.parse(path.read_text(encoding='utf-8'))
        named = {target.id: node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                 for target in node.targets if isinstance(target, ast.Name) and isinstance(node.value, ast.Dict)}
        name = '.'.join(path.relative_to(settings.BASE_DIR).with_suffix('').parts)

        def kind_of(payload):
            if isinstance(payload, ast.Name):
                payload = named.get(payload.id)
            if not isinstance(payload, ast.Dict):
                return None
            for key, value in zip(payload.keys, payload.values, strict=True):
                if key is None:  # {**payload, ...}
                    found = kind_of(value)
                    if found:
                        return found
                elif isinstance(key, ast.Constant) and key.value == 'type':
                    return value.value if isinstance(value, ast.Constant) else getattr(import_module(name), value.id)
            return None

        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func) in ('Job.objects.create', 'Job.all_objects.create'):
                payloads = [word.value for word in node.keywords if word.arg == 'payload']
                if payloads:  # The jobs API passes checked data through instead; it creates plain jobs.
                    yield node.lineno, kind_of(payloads[0])

    def test_every_created_kind_is_registered(self):
        root, seen = Path(settings.BASE_DIR) / 'modelanvil', set()
        for path in root.rglob('*.py'):
            if path.name.startswith('test') or 'Job.' not in path.read_text(encoding='utf-8'):
                continue
            for line, kind in self.created_kinds(path):
                self.assertIn(kind, kinds.JOB_KINDS, f'{path}:{line} queues a job whose kind is not in modelanvil/jobs/kinds.py')
                seen.add(kind)
        self.assertEqual(seen, set(kinds.JOB_KINDS))

    def test_every_finalizer_exists(self):
        for kind, rules in kinds.JOB_KINDS.items():
            with self.subTest(kind):
                module, name = rules.finalizer.split(':')
                self.assertTrue(callable(getattr(import_module(module), name)))
