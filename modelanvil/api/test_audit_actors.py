"""Every audit event says who acted: a person, a key, an agent, a worker, or ModelAnvil with a reason."""
import ast
import uuid
from pathlib import Path
from unittest.mock import patch

from django.conf import settings
from django.core.cache import cache
from django.db.models.signals import post_save
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.agent_access.models import AgentClient, AgentGrant
from modelanvil.api.test_viewer_read_only import NOT_ROLE_GATED, api_paths
from modelanvil.core.audit_actors import ActorMissing
from modelanvil.core.models import AuditEvent, record_audit, record_system_audit
from modelanvil.core.tenancy import reset_context
from modelanvil.core.test_runner import refuse_unnamed_audit
from modelanvil.identity.models import ApiKey, Membership, Project, Role, Team, Tenant, User, generate_api_key
from modelanvil.jobs.models import Worker, WorkerCredential, WorkerPool, generate_worker_credential

PASSWORD = 'a-long-testing-password-937!'


class Workspace(TestCase):
    def setUp(self):
        reset_context(); cache.clear(); self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(slug='named', name='Named')
        self.project = Project.all_objects.create(
            tenant_id=self.tenant.pk, team=Team.all_objects.create(tenant_id=self.tenant.pk, name='T', slug='t'), name='P', slug='p')
        self.dana = self.person('dana@example.invalid', 'Dana', Role.OWNER)
        self.pool = WorkerPool.all_objects.create(tenant_id=self.tenant.pk, name='pool')
        self.worker = Worker.all_objects.create(tenant_id=self.tenant.pk, pool=self.pool, name='Garage computer')

    def person(self, email, name, role):
        user = User.objects.create_user(email, PASSWORD, name=name)
        Membership.objects.create(tenant=self.tenant, user=user, role=role)
        return user

    def key(self, name='Night script', role=Role.OWNER, user=None):
        secret, hashed = generate_api_key()
        return ApiKey.objects.create(tenant=self.tenant, role=role, created_by=user, name=name, secret_hash=hashed), secret

    def client_with(self, secret):
        client = APIClient(); client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        return client

    def browser(self, email='dana@example.invalid'):
        client = APIClient(enforce_csrf_checks=True); client.get('/api/v1/accounts/status/')
        signed = client.post('/api/v1/accounts/signin/', {'email': email, 'password': PASSWORD}, format='json',
                             HTTP_X_CSRFTOKEN=client.cookies['csrftoken'].value)
        self.assertEqual(signed.status_code, 200, signed.data)
        client.credentials(HTTP_X_CSRFTOKEN=client.cookies['csrftoken'].value, HTTP_X_PROJECT_ID=str(self.project.pk))
        return client

    def privacy(self, client):
        response = client.put('/api/v1/privacy/', PRIVACY, format='json')
        self.assertEqual(response.status_code, 200, response.data)
        return AuditEvent.all_objects.get(resource_type='project_privacy')


PLUGIN = 'answer-style'
PRIVACY = {'offline': False, 'acquisition_origins': [], 'external_generation_targets': [], 'mcp_targets': [],
           'code_execution': False, 'measurement_retention_days': 30}


class ActorTests(Workspace):
    def test_a_person_in_the_browser(self):
        event = self.privacy(self.browser())
        self.assertEqual((event.actor_type, event.person_id, event.person_name), ('person', self.dana.pk, 'Dana'))

    def test_a_key_keeps_its_name_and_its_creator_after_it_is_removed(self):
        key, secret = self.key(user=self.dana)
        event = self.privacy(self.client_with(secret))
        key_id = key.pk
        key.delete(); event.refresh_from_db()
        self.assertEqual((event.actor_type, event.actor_id, event.actor_name, event.person_name), ('key', key_id, 'Night script', 'Dana'))

    def test_an_agent_names_the_app_and_the_person_who_connected_it(self):
        from modelanvil.agent_access.dispatch import Dispatcher
        key, _ = self.key(name='Agent: Desk', user=self.dana)
        AgentGrant.objects.create(tenant=self.tenant, client=AgentClient.objects.create(client_id='desk', name='Desk agent'),
                                  user=self.dana, api_key=key, role=Role.OWNER)

        class Outer:
            scheme, META = 'http', {}

            @staticmethod
            def get_host():
                return 'testserver'
        result = Dispatcher(Outer(), agent_key_id=key.pk, project_id=self.project.pk).call('PUT', '/api/v1/privacy/', body=PRIVACY)
        self.assertEqual(result.status, 200, result.data)
        event = AuditEvent.all_objects.get(resource_type='project_privacy')
        self.assertEqual((event.actor_type, event.actor_name, event.person_name), ('agent', 'Desk agent', 'Dana'))
        with self.assertRaises(ActorMissing):  # the agent does not stay behind as the actor of later work
            record_audit('update', 'worker')

    def test_a_worker_is_named_by_its_computer(self):
        token, hashed = generate_worker_credential()
        WorkerCredential.all_objects.create(tenant_id=self.tenant.pk, worker=self.worker, secret_hash=hashed)
        from modelanvil.jobs.models import Job
        Job.all_objects.create(tenant_id=self.tenant.pk, pool=self.pool, name='Work', project_id=self.project.pk)
        client = APIClient(); client.credentials(HTTP_AUTHORIZATION=f'Bearer {token}')
        claimed = client.post('/api/v1/workers/claim/', {'worker_id': self.worker.pk, 'pool': 'pool'}, format='json')
        self.assertEqual(claimed.status_code, 200, claimed.content)
        event = AuditEvent.all_objects.get(resource_type='job')
        self.assertEqual((event.actor_type, event.actor_name), ('worker', 'Garage computer'))

    def test_a_background_job_is_the_system_and_says_why(self):
        event = record_system_audit('delete', 'expired_measurements', reason='Daily clean-up', tenant_id=self.tenant.pk)
        self.assertEqual((event.actor_type, event.actor_id, event.system_reason), ('system', None, 'Daily clean-up'))
        with self.assertRaises(ValueError):
            record_system_audit('delete', 'expired_measurements', reason=' ', tenant_id=self.tenant.pk)

    def test_a_call_that_names_nobody_fails(self):
        with self.assertRaises(ActorMissing):
            record_audit('update', 'worker', tenant_id=self.tenant.pk)
        self.assertFalse(AuditEvent.all_objects.exists())

    def test_a_service_that_calls_every_caller_a_user_still_names_the_key(self):
        key, _ = self.key(user=self.dana)
        event = record_audit('exchange.share', 'model_version', actor_id=str(key.pk), actor_kind='user', tenant_id=self.tenant.pk)
        self.assertEqual((event.actor_type, event.actor_kind, event.actor_name), ('key', 'api_key', 'Night script'))


class HistoryPageTests(Workspace):
    def shown(self, secret, **query):
        response = self.client_with(secret).get('/api/v1/audit/', {'scope': 'tenant', **query})
        self.assertEqual(response.status_code, 200, response.data)
        return response

    def test_an_owner_sees_key_creator_and_address_and_a_viewer_sees_no_address(self):
        _, owner = self.key(user=self.dana)
        self.privacy(self.client_with(owner))
        actor = self.shown(owner).data['results'][0]['actor']
        self.assertEqual(actor, {'recorded': True, 'type': 'key', 'name': 'Night script', 'reason': '',
                                 'person': {'id': str(self.dana.pk), 'name': 'Dana', 'email': 'dana@example.invalid'}})
        _, viewer = self.key('Viewer', Role.VIEWER, self.person('vic@example.invalid', 'Vic', Role.VIEWER))
        for path in ('/api/v1/audit/', '/api/v1/audit/export/'):
            answer = self.client_with(viewer).get(path, {'scope': 'tenant'})
            self.assertEqual(answer.data['results'][0]['actor']['person'], {'id': str(self.dana.pk), 'name': 'Dana'})
            self.assertNotIn('@', answer.content.decode())

    def test_an_address_used_as_a_name_is_not_copied(self):
        self.dana.name = 'dana@example.invalid'; self.dana.save()
        self.assertEqual(self.privacy(self.browser()).person_name, '')

    def test_old_events_say_not_recorded_or_what_the_recorded_id_stands_for(self):
        key, secret = self.key(user=self.dana)
        old = {'tenant_id': self.tenant.pk, 'action': 'update', 'result': 'ok'}
        AuditEvent.all_objects.create(resource_type='nobody', **old)
        AuditEvent.all_objects.create(resource_type='known', actor_id=key.pk, actor_kind='api_key', **old)
        AuditEvent.all_objects.create(resource_type='gone', actor_id=uuid.uuid4(), actor_kind='api_key', **old)
        AuditEvent.all_objects.create(resource_type='worker', input_snapshot={'actor_reference': 'worker_credential:4'}, actor_kind='worker', **old)
        with self.assertNumQueries(9):  # flat: two of these look up the names for the whole page
            rows = {row['resource_type']: row['actor'] for row in self.shown(secret).data['results']}
        self.assertFalse(rows['nobody']['recorded'])
        self.assertEqual((rows['known']['name'], rows['known']['person']['name']), ('Night script', 'Dana'))
        self.assertEqual((rows['gone']['type'], rows['gone']['name'], rows['gone']['person']), ('key', '', None))
        self.assertEqual((rows['worker']['type'], rows['worker']['name']), ('worker', 'worker_credential:4'))

    def test_filtering_by_a_person_finds_their_browser_and_their_keys(self):
        _, secret = self.key(user=self.dana)
        self.privacy(self.browser())
        record_audit('create', 'thing', actor_id=ApiKey.objects.get(name='Night script').pk, actor_kind='api_key', tenant_id=self.tenant.pk)
        record_system_audit('create', 'other', reason='Schedule', tenant_id=self.tenant.pk)
        self.assertEqual({row['resource_type'] for row in self.shown(secret, actor=str(self.dana.pk)).data['results']}, {'project_privacy', 'thing'})


@override_settings(ALLOWED_HOSTS=['testserver'])
class NoUnnamedEventTests(Workspace):
    """Makes write requests and reads what they left in the history. Every other test is checked too: see ``refuse_unnamed_audit``."""

    def writes(self):
        pool, worker = self.pool.pk, self.worker.pk
        return [
            ('put', '/api/v1/privacy/', PRIVACY),
            ('post', '/api/v1/jobs/', {'name': 'Job', 'pool': pool, 'payload': {}}),
            ('post', '/api/v1/privacy/purge-measurements/', {'confirm': 'delete_expired_measurements'}),
            ('post', '/api/v1/budget-policies/', {'name': 'Limit', 'unit': 'training_steps', 'limit_amount': '10', 'period': 'lifetime', 'currency': ''}),
            ('post', '/api/v1/plugins/install/', {'bundled': PLUGIN}),
            ('post', f'/api/v1/plugins/{PLUGIN}/enable/', {}),
            ('post', f'/api/v1/plugins/{PLUGIN}/uninstall/', {}),
            ('post', '/api/v1/workers/register/', {'worker_name': 'new', 'pool': 'pool', 'slots': 1}),
            ('post', f'/api/v1/worker-inventory/{worker}/drain/', {'draining': True}),
            ('post', f'/api/v1/workers/{worker}/drain/', {}),
            ('post', f'/api/v1/workers/{worker}/activate/', {}),
            ('post', f'/api/v1/workers/pools/{pool}/activate/', {}),
            ('post', f'/api/v1/worker-pools/{pool}/drain/', {'draining': True}),
            ('post', f'/api/v1/worker-pools/{pool}/result-policy/', {'result_egress': 'metadata_only'}),
        ]

    def walk(self):
        return [(method, path, {}) for path in api_paths() if path not in NOT_ROLE_GATED for method in ('post', 'put', 'patch', 'delete')]

    def unnamed(self):
        """``(routes whose events name nobody, how many events were written)``"""
        _, secret = self.key(user=self.dana)
        client, seen, routes = self.client_with(secret), 0, []
        client.credentials(**client._credentials, HTTP_IDEMPOTENCY_KEY='walk')
        post_save.disconnect(sender=AuditEvent, dispatch_uid='refuse-unnamed-audit')
        self.addCleanup(post_save.connect, refuse_unnamed_audit, sender=AuditEvent, dispatch_uid='refuse-unnamed-audit')
        writes = self.writes()
        for number, (method, path, body) in enumerate([*writes, *self.walk()]):
            response = getattr(client, method)(path, body, format='json')
            if number < len(writes):
                self.assertLess(response.status_code, 300, f'{method} {path}: {response.content}')
            events = list(AuditEvent.all_objects.order_by('pk')[seen:]); seen += len(events)
            routes += [f'{method.upper()} {path}' for event in events if event.actor_type in ('', 'system')]
        return routes, seen

    def test_no_write_leaves_an_event_without_an_actor(self):
        routes, seen = self.unnamed()
        self.assertEqual(routes, [])
        self.assertGreaterEqual(seen, 14, 'The walk no longer reaches routes that write to the history.')

    def test_removing_one_actor_names_the_route(self):
        def anonymous(action, resource_type, resource_id=None, **kwargs):
            return record_system_audit(action, resource_type, resource_id, reason='Forgot the person', tenant_id=self.tenant.pk)
        with patch('modelanvil.api.views.privacy.record_audit', anonymous):
            self.assertEqual(self.unnamed()[0][:1], ['PUT /api/v1/privacy/'])

    def test_every_other_test_would_notice_too(self):
        _, secret = self.key(user=self.dana)

        def anonymous(*args, **kwargs):
            return record_system_audit('update', 'project_privacy', reason='Forgot the person', tenant_id=self.tenant.pk)
        with patch('modelanvil.api.views.privacy.record_audit', anonymous), self.assertLogs('modelanvil.core', 'ERROR') as logs:
            self.assertEqual(self.client_with(secret).put('/api/v1/privacy/', PRIVACY, format='json').status_code, 500)
        self.assertIn('PUT /api/v1/privacy/ wrote the audit event update without naming who asked', logs.output[0] + str(logs.records[0].exc_info[1]))

    def test_the_code_writes_events_only_through_the_two_named_calls(self):
        """Request code may not call its work the system's, and nothing builds an event by hand or calls an actor ``system``."""
        root, problems = Path(settings.BASE_DIR) / 'modelanvil', []
        for path in sorted(root.rglob('*.py')):
            name = path.relative_to(root).as_posix()
            if path.name.startswith('test') or 'migrations' in name or name in ('core/models.py', 'core/audit_actors.py'):
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if not isinstance(node, ast.Call):
                    continue
                called = ast.unparse(node.func)
                system = called.endswith('record_system_audit')
                if system and ('views' in name):
                    problems.append(f'{name}:{node.lineno} answers a request but calls it system work')
                if called == 'AuditEvent' or called.startswith('AuditEvent.') and called.endswith(('.create', '.bulk_create', '.get_or_create')):
                    problems.append(f'{name}:{node.lineno} writes an event by hand')
                if called.endswith('record_audit') and any(k.arg == 'actor_kind' and 'system' in ast.unparse(k.value) for k in node.keywords):
                    problems.append(f'{name}:{node.lineno} calls an actor "system"; use record_system_audit with a reason')
        self.assertEqual(problems, [])
