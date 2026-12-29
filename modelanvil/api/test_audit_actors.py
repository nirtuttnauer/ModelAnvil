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
from modelanvil.core.models import WORKSPACE_EVENTS, AuditEvent, record_audit, record_system_audit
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


class AccessTests(Workspace):
    """Every change to who may do what is one event, with the person or key that made it."""

    def setUp(self):
        super().setUp()
        self.owner = self.browser()

    def events(self, kind):
        return [(event.action, {key: value for key, value in event.input_snapshot.items() if key not in ('person', 'membership')})
                for event in AuditEvent.all_objects.filter(resource_type=kind).order_by('id')]

    def send(self, method, path, body=None, expect=200, client=None):
        response = getattr(client or self.owner, method)(f'/api/v1/{path}', body, format='json')
        self.assertEqual(response.status_code, expect, response.content)
        return response.json() if response.content else None

    def test_api_keys(self):
        made = self.send('post', 'api-keys/', {'name': 'Secret plan key', 'role': 'viewer'}, 201)
        path = f'api-keys/{made["id"]}/'
        self.send('patch', path, {'role': 'engineer'})
        self.send('patch', path, {'role': 'engineer'})  # nothing changed, nothing recorded
        self.send('delete', path, expect=204)
        self.send('delete', path, expect=204)
        self.assertEqual(self.events('api_key'), [('api_key.create', {'role': 'viewer', 'for_project': None, 'expires_at': None}),
                                                 ('api_key.update', {'changed': ['role'], 'from': 'viewer', 'to': 'engineer'}), ('api_key.delete', {'role': 'engineer'})])
        for event in AuditEvent.all_objects.filter(resource_type='api_key'):
            self.assertEqual((str(event.resource_id), event.person_name), (made['id'], 'Dana'))
            self.assertNotIn(made['secret'], str(event.input_snapshot))

    def test_refused_changes_record_nothing(self):
        _, manager = self.key(role=Role.MANAGER)
        client = self.client_with(manager)
        self.send('post', 'api-keys/', {'name': 'x', 'role': 'owner'}, 400, client)
        self.send('post', 'memberships/', {'email': 'x@example.invalid', 'role': 'viewer'}, 403, client)
        self.assertFalse(AuditEvent.all_objects.exists())

    def test_roles_in_the_workspace(self):
        made = self.send('post', 'memberships/', {'email': 'omer@example.invalid', 'role': 'viewer'}, 201)
        self.send('post', 'memberships/', {'email': 'omer@example.invalid', 'role': 'viewer'}, 201)  # the same role again
        self.send('patch', f'memberships/{made["id"]}/', {'role': 'engineer'})
        self.send('delete', f'memberships/{made["id"]}/', expect=204)
        self.assertEqual(self.events('membership'), [('membership.create', {'role': 'viewer'}), ('membership.role_change', {'from': 'viewer', 'to': 'engineer'}),
                                                    ('membership.delete', {'role': 'engineer', 'api_keys_stopped': 0})])
        for event in AuditEvent.all_objects.all():
            self.assertEqual(event.input_snapshot['person'], made['user_id'])
            self.assertNotIn('omer', str(event.input_snapshot))  # an address never lands in the history

    def test_roles_in_teams_and_projects_and_between_projects(self):
        team = str(self.project.team_id); project = str(self.project.pk)
        for path, kind, field, owner in (('team-memberships/', 'team_membership', 'team', team), ('project-memberships/', 'project_membership', 'project', project)):
            made = self.send('post', path, {field: owner, 'user': 'omer@example.invalid', 'role': 'viewer'}, 201)
            self.send('patch', f'{path}{made["id"]}/', {'role': 'engineer'})
            self.send('delete', f'{path}{made["id"]}/', expect=204)
            self.assertEqual([action for action, _ in self.events(kind)], [f'{kind}.create', f'{kind}.role_change', f'{kind}.delete'])
            self.assertEqual({facts[f'for_{field}'] for _, facts in self.events(kind)}, {owner})
        other = Project.all_objects.create(tenant_id=self.tenant.pk, team_id=self.project.team_id, name='Q', slug='q')
        grant = {'project': project, 'granted_to_project': str(other.pk), 'role': 'viewer'}
        made = self.send('post', 'project-grants/', grant, 201)
        self.send('post', 'project-grants/', grant, 201)
        self.send('patch', f'project-grants/{made["id"]}/', {'role': 'engineer'})
        self.send('delete', f'project-grants/{made["id"]}/', expect=204)
        self.assertEqual([action for action, _ in self.events('project_grant')], ['project_grant.create', 'project_grant.role_change', 'project_grant.delete'])

    def every_workspace_change(self):
        """Each kind of change and each action on it, made in the web app while a project is open."""
        email = {'email': 'omer@example.invalid', 'user': 'omer@example.invalid', 'role': 'viewer'}
        other = Project.all_objects.create(tenant_id=self.tenant.pk, team_id=self.project.team_id, name='Q', slug='q')
        for path, body in (('api-keys/', {'name': 'x', 'role': 'viewer'}), ('memberships/', email), ('team-memberships/', {**email, 'team': str(self.project.team_id)}),
                           ('project-memberships/', {**email, 'project': str(self.project.pk)}),
                           ('project-grants/', {'project': str(self.project.pk), 'granted_to_project': str(other.pk), 'role': 'viewer'})):
            made = self.send('post', path, body, 201)
            self.send('patch', f'{path}{made["id"]}/', {'role': 'engineer'})
            self.send('delete', f'{path}{made["id"]}/', expect=204)
        invited = self.send('post', 'accounts/invitations/', {'email': 'noa@example.invalid', 'role': 'viewer'}, 201)
        self.send('post', 'accounts/invitations/accept/', {'email': 'noa@example.invalid', 'name': 'Noa', 'password': PASSWORD, 'code': invited['invite_code']}, client=APIClient())
        self.send('post', 'accounts/invitations/', {'email': 'gil@example.invalid', 'role': 'viewer'}, 201)
        pending = next(row['id'] for row in self.send('get', 'accounts/invitations/')['invitations'] if row['status'] == 'pending')
        self.send('delete', f'accounts/invitations/{pending}/', expect=204)

    ACTIONS = {'api_key': ('create', 'update', 'delete'), 'invitation': ('create', 'accept', 'delete'),
               **dict.fromkeys(('membership', 'team_membership', 'project_membership', 'project_grant'), ('create', 'role_change', 'delete'))}

    def check_who_sees(self, expected):
        """Only administrators of the workspace see these events, by every way to ask for them."""
        project = str(self.project.pk)
        limited = {role: self.key(role=role) for role in (Role.ADMIN, Role.VIEWER)}
        ApiKey.objects.filter(pk__in=[key.pk for key, _ in limited.values()]).update(project=self.project)
        event = AuditEvent.all_objects.filter(resource_type='invitation').first()
        for name, secret, administrator in (('owner', self.key(role=Role.OWNER)[1], True), ('admin', self.key(role=Role.ADMIN)[1], True),
                                            ('manager', self.key(role=Role.MANAGER)[1], False), ('viewer', self.key(role=Role.VIEWER)[1], False),
                                            ('admin of one project', limited[Role.ADMIN][1], False), ('viewer of one project', limited[Role.VIEWER][1], False)):
            for header in (project, None):
                client = self.client_with(secret)
                if header is None:
                    client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
                for path in ('audit/', 'audit/export/'):
                    for query in ({}, {'scope': 'project'}, {'scope': 'tenant'}):
                        if 'one project' in name and query == {'scope': 'tenant'}:
                            continue  # refused as a whole
                        with self.subTest(name, header=bool(header), path=path, **query):
                            answer = client.get(f'/api/v1/{path}', query)
                            self.assertEqual(answer.status_code, 200, answer.content)
                            seen = {row['action'] for row in answer.data['results'] if row['resource_type'] in WORKSPACE_EVENTS}
                            self.assertEqual(seen, expected if administrator else set())
                with self.subTest(name, header=bool(header), one=True):
                    for path in (f'audit/{event.event_id}/', f'audit/{event.event_id}/resource-state/'):
                        self.assertEqual(client.get(f'/api/v1/{path}').status_code, 200 if administrator else 404)

    def test_only_administrators_see_workspace_changes(self):
        self.every_workspace_change()
        expected = {f'{kind}.{action}' for kind, actions in self.ACTIONS.items() for action in actions}
        self.assertEqual(set(AuditEvent.all_objects.values_list('action', flat=True)), expected)
        self.assertEqual(set(AuditEvent.all_objects.values_list('project_id', flat=True)), {None})  # whichever project was open
        self.check_who_sees(expected)

    def test_events_saved_with_the_open_project_are_shown_by_the_same_rule(self):
        for kind in WORKSPACE_EVENTS:
            AuditEvent.all_objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, action=f'{kind}.delete'[:32], resource_type=kind,
                                          resource_id=self.project.pk, actor_kind='user', actor_type='person', result='ok')
        self.check_who_sees({f'{kind}.delete' for kind in WORKSPACE_EVENTS})

    def test_invitations(self):
        invited = self.send('post', 'accounts/invitations/', {'email': 'noa@example.invalid', 'role': 'engineer'}, 201)
        self.send('post', 'accounts/invitations/accept/', {'email': 'noa@example.invalid', 'name': 'Noa', 'password': PASSWORD, 'code': invited['invite_code']},
                  expect=200, client=APIClient())
        self.send('post', 'accounts/invitations/', {'email': 'gil@example.invalid', 'role': 'viewer'}, 201)
        pending = next(row['id'] for row in self.send('get', 'accounts/invitations/')['invitations'] if row['status'] == 'pending')
        for _ in range(2):
            self.send('delete', f'accounts/invitations/{pending}/', expect=204)
        self.assertEqual(self.events('invitation'), [('invitation.create', {'role': 'engineer'}), ('invitation.accept', {'role': 'engineer'}),
                                                    ('invitation.create', {'role': 'viewer'}), ('invitation.delete', {'role': 'viewer'})])
        self.assertEqual([event.person_name for event in AuditEvent.all_objects.order_by('id')], ['Dana', 'Noa', 'Dana', 'Dana'])
        self.assertNotIn('example.invalid', str(list(AuditEvent.all_objects.values_list('input_snapshot'))))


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
