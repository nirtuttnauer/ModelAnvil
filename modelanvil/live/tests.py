"""Live channel: tickets, change recording, and the WebSocket hub end to end."""

import asyncio
import json

from django.core.cache import cache
from django.test import TestCase, TransactionTestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Membership, Project, Team, Tenant, User, generate_api_key
from modelanvil.live import hub as hub_module
from modelanvil.live.changes import resource_for
from modelanvil.live.identity import issue_ticket, read_ticket
from modelanvil.live.models import LiveChange


def workspace(slug='live'):
    tenant = Tenant.objects.create(slug=slug, name=slug.title())
    team = Team.all_objects.create(tenant_id=tenant.pk, name='Team', slug='team')
    project = Project.all_objects.create(tenant_id=tenant.pk, team=team, name='Project', slug='project')
    other = Project.all_objects.create(tenant_id=tenant.pk, team=team, name='Other', slug='other')
    return tenant, project, other


def teammate(tenant, role, name):
    user = User.objects.create(email=f'{name.lower()}-{tenant.slug}@example.invalid', name=name)
    Membership.objects.create(tenant=tenant, user=user, role=role)
    secret, hashed = generate_api_key()
    key = ApiKey.objects.create(tenant=tenant, role=role, created_by=user, name=name, secret_hash=hashed)
    return user, key, secret


def client_for(secret, project):
    client = APIClient()
    client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret, HTTP_X_PROJECT_ID=str(project.pk))
    return client


@override_settings(ALLOWED_HOSTS=['testserver'])
class TicketTests(TestCase):
    def setUp(self):
        reset_context(); cache.clear()
        self.tenant, self.project, _ = workspace()

    def test_viewer_gets_a_ticket_for_the_active_project(self):
        _, key, secret = teammate(self.tenant, 'viewer', 'Vera')
        response = client_for(secret, self.project).post('/api/v1/live/ticket/')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response['Cache-Control'], 'no-store')
        body = response.json()
        self.assertTrue(body['enabled'])
        self.assertEqual(body['path'], '/api/v1/live/socket/')
        self.assertEqual(body['you'], {'user': str(key.created_by_id), 'name': 'Vera', 'role': 'viewer'})
        person = read_ticket(body['ticket'])
        self.assertEqual((person.tenant_id, person.project_id, person.role), (str(self.tenant.pk), str(self.project.pk), 'viewer'))

    def test_signed_out_callers_get_no_ticket(self):
        self.assertIn(APIClient().post('/api/v1/live/ticket/').status_code, (401, 403))

    @override_settings(MODELANVIL_LIVE_ENABLED=False)
    def test_turned_off_says_so(self):
        _, _, secret = teammate(self.tenant, 'owner', 'Olga')
        self.assertEqual(client_for(secret, self.project).post('/api/v1/live/ticket/').json(), {'enabled': False})

    def test_forged_and_expired_tickets_are_refused(self):
        _, key, secret = teammate(self.tenant, 'owner', 'Olga')
        ticket = client_for(secret, self.project).post('/api/v1/live/ticket/').json()['ticket']
        # Change a character of the signature for sure (replacing it with a fixed letter could leave it the same).
        self.assertIsNone(read_ticket(ticket[:-2] + ('A' if ticket[-2] != 'A' else 'B') + ticket[-1]))
        self.assertIsNone(read_ticket(ticket, max_age=-1))
        self.assertIsNone(read_ticket(''))
        self.assertIsNone(read_ticket('x' * 5000))


@override_settings(ALLOWED_HOSTS=['testserver'])
class ChangeRecordingTests(TestCase):
    def setUp(self):
        reset_context(); cache.clear()
        self.tenant, self.project, _ = workspace()

    def test_resource_names_never_carry_ids_or_quiet_routes(self):
        self.assertEqual(resource_for('/api/v1/data-sources/0190/'), 'data-sources')
        self.assertIsNone(resource_for('/api/v1/live/ticket/'))
        self.assertIsNone(resource_for('/api/v1/accounts/signin/'))
        self.assertIsNone(resource_for('/api/v1/inference/models/x/completions/'))
        self.assertIsNone(resource_for('/admin/'))

    def test_a_successful_write_is_recorded_with_who_made_it(self):
        _, key, secret = teammate(self.tenant, 'engineer', 'Eli')
        response = client_for(secret, self.project).post('/api/v1/data-sources/', {'name': 'Tickets', 'kind': 'upload', 'configuration': {}}, format='json')
        self.assertEqual(response.status_code, 201, response.content)
        change = LiveChange.objects.get()
        self.assertEqual((change.resource, change.method, change.actor_name), ('data-sources', 'POST', 'Eli'))
        self.assertEqual((change.tenant_id, change.project_id, change.actor_key_id), (self.tenant.pk, self.project.pk, key.pk))

    def test_reads_and_refused_writes_are_not_recorded(self):
        _, _, secret = teammate(self.tenant, 'viewer', 'Vera')
        client = client_for(secret, self.project)
        self.assertEqual(client.get('/api/v1/data-sources/').status_code, 200)
        self.assertEqual(client.post('/api/v1/data-sources/', {'name': 'Nope', 'kind': 'upload', 'configuration': {}}, format='json').status_code, 403)
        self.assertEqual(client.post('/api/v1/live/ticket/').status_code, 200)
        self.assertFalse(LiveChange.objects.exists())


class FakeSocket:
    """One browser on the live channel, driven through the ASGI interface."""

    def __init__(self, ticket, origin=None, host='testserver'):
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.outbox: asyncio.Queue = asyncio.Queue()
        headers = [(b'host', host.encode())] + ([(b'origin', origin.encode())] if origin else [])
        scope = {'type': 'websocket', 'path': '/api/v1/live/socket/', 'query_string': f'ticket={ticket}'.encode(), 'headers': headers}
        self.inbox.put_nowait({'type': 'websocket.connect'})
        self.task = asyncio.ensure_future(hub_module.live_app(scope, self.inbox.get, self.outbox.put))

    async def next(self, kind=None, timeout=3):
        while True:
            event = await asyncio.wait_for(self.outbox.get(), timeout)
            if event['type'] == 'websocket.close':
                return {'closed': event.get('code')}
            if event['type'] == 'websocket.send':
                message = json.loads(event['text'])
                if kind is None or message['t'] == kind:
                    return message

    def say(self, **message):
        self.inbox.put_nowait({'type': 'websocket.receive', 'text': json.dumps(message)})

    async def hang_up(self):
        self.inbox.put_nowait({'type': 'websocket.disconnect'})
        await asyncio.wait_for(self.task, 3)


@override_settings(ALLOWED_HOSTS=['testserver'])
class HubTests(TransactionTestCase):
    def setUp(self):
        reset_context(); cache.clear()
        hub_module.hub = hub_module.Hub()
        self.tenant, self.project, self.other = workspace()
        self.owner, self.owner_key, self.owner_secret = teammate(self.tenant, 'owner', 'Olga')
        self.viewer, self.viewer_key, self.viewer_secret = teammate(self.tenant, 'viewer', 'Vera')

    def ticket(self, secret, project=None):
        return client_for(secret, project or self.project).post('/api/v1/live/ticket/').json()['ticket']

    def run_async(self, coro):
        asyncio.run(asyncio.wait_for(coro, 20))

    def test_two_teammates_see_each_other_move_click_and_edit(self):
        olga_ticket, vera_ticket = self.ticket(self.owner_secret), self.ticket(self.viewer_secret)

        async def scenario():
            olga = FakeSocket(olga_ticket)
            welcome = await olga.next('welcome')
            self.assertEqual(welcome['peers'], [])
            self.assertEqual(welcome['you']['name'], 'Olga')
            olga.say(t='state', page='datasets', title='Datasets')
            await asyncio.sleep(0.05)

            vera = FakeSocket(vera_ticket)
            welcome = await vera.next('welcome')
            self.assertEqual([(p['name'], p['role'], p['page']) for p in welcome['peers']], [('Olga', 'owner', 'datasets')])
            joined = await olga.next('join')
            self.assertEqual((joined['peer']['name'], joined['peer']['role']), ('Vera', 'viewer'))

            vera.say(t='state', page='datasets', title='Datasets')
            self.assertEqual((await olga.next('state'))['page'], 'datasets')
            vera.say(t='cursor', x=0.25, y=420)
            cursor = await olga.next('cursor')
            self.assertEqual((cursor['x'], cursor['y'], cursor['page'], cursor['id']), (0.25, 420, 'datasets', joined['peer']['id']))
            olga.say(t='click', x=0.5, y=10)
            self.assertEqual((await vera.next('click'))['x'], 0.5)
            olga.say(t='focus', field='dataset-name')
            self.assertEqual((await vera.next('focus'))['field'], 'dataset-name')

            # Junk is ignored, not echoed or fatal.
            vera.say(t='cursor', x=7, y='a')
            self.assertEqual((await olga.next('cursor'))['x'], None)
            vera.inbox.put_nowait({'type': 'websocket.receive', 'text': 'not json'})
            vera.say(t='ping')
            self.assertEqual((await vera.next('pong'))['t'], 'pong')

            await vera.hang_up()
            self.assertEqual((await olga.next('leave'))['id'], joined['peer']['id'])
            await olga.hang_up()
            self.assertEqual(hub_module.hub.rooms, {})

        self.run_async(scenario())

    def test_rooms_are_per_project_and_tickets_work_once(self):
        olga_ticket = self.ticket(self.owner_secret)
        elsewhere = self.ticket(self.viewer_secret, self.other)

        async def scenario():
            olga = FakeSocket(olga_ticket)
            await olga.next('welcome')
            vera = FakeSocket(elsewhere)
            self.assertEqual((await vera.next('welcome'))['peers'], [])
            replay = FakeSocket(olga_ticket)
            self.assertEqual(await replay.next(), {'closed': hub_module.CLOSE_TICKET})
            forged = FakeSocket('nope')
            self.assertEqual(await forged.next(), {'closed': hub_module.CLOSE_TICKET})
            await olga.hang_up(); await vera.hang_up()

        self.run_async(scenario())

    def test_other_sites_cannot_open_the_channel(self):
        ticket = self.ticket(self.owner_secret)

        async def scenario():
            evil = FakeSocket(ticket, origin='https://evil.example')
            self.assertEqual(await evil.next(), {'closed': 1008})
            same = FakeSocket(ticket, origin='http://testserver')
            self.assertEqual((await same.next('welcome'))['t'], 'welcome')
            await same.hang_up()

        self.run_async(scenario())

    def test_a_teammates_write_reaches_everyone_else_but_not_themselves(self):
        olga_ticket, vera_ticket = self.ticket(self.owner_secret), self.ticket(self.viewer_secret)
        other_ticket = self.ticket(self.owner_secret, self.other)

        async def scenario():
            olga, vera, away = FakeSocket(olga_ticket), FakeSocket(vera_ticket), FakeSocket(other_ticket)
            for sock in (olga, vera, away):
                await sock.next('welcome')
            await asyncio.sleep(0.4)  # the tail starts from the newest change
            response = await asyncio.to_thread(lambda: client_for(self.owner_secret, self.project).post(
                '/api/v1/data-sources/', {'name': 'Live', 'kind': 'upload', 'configuration': {}}, format='json'))
            self.assertEqual(response.status_code, 201)
            change = await vera.next('change')
            self.assertEqual((change['resource'], change['method'], change['actor']['name']), ('data-sources', 'POST', 'Olga'))
            with self.assertRaises(asyncio.TimeoutError):
                await olga.next('change', timeout=0.8)
            with self.assertRaises(asyncio.TimeoutError):
                await away.next('change', timeout=0.3)
            for sock in (olga, vera, away):
                await sock.hang_up()

        self.run_async(scenario())

    def test_removed_teammates_are_disconnected(self):
        vera_ticket = self.ticket(self.viewer_secret)

        async def scenario():
            vera = FakeSocket(vera_ticket)
            await vera.next('welcome')
            await asyncio.to_thread(lambda: Membership.objects.filter(user=self.viewer).delete())
            await hub_module.hub.revalidate()
            self.assertEqual(await vera.next(), {'closed': hub_module.CLOSE_REVOKED})
            await vera.hang_up()

        self.run_async(scenario())

    def test_flooding_is_rate_limited(self):
        olga_ticket, vera_ticket = self.ticket(self.owner_secret), self.ticket(self.viewer_secret)

        async def scenario():
            olga, vera = FakeSocket(olga_ticket), FakeSocket(vera_ticket)
            await olga.next('welcome'); await vera.next('welcome')
            await olga.next('join')
            for i in range(400):
                vera.say(t='cursor', x=0.5, y=i)
            await asyncio.sleep(0.3)
            received = 0
            while not olga.outbox.empty():
                event = olga.outbox.get_nowait()
                received += event['type'] == 'websocket.send' and json.loads(event['text'])['t'] == 'cursor'
            self.assertLess(received, 200)
            self.assertGreater(received, 50)
            await olga.hang_up(); await vera.hang_up()

        self.run_async(scenario())


class ConnectionCloseTests(TestCase):
    def test_closing_a_full_queue_still_wakes_the_writer(self):
        async def scenario():
            person = hub_module.Person(key_id='k', user_id='u', name='Ada', role='viewer', tenant_id='t', project_id='p')
            conn = hub_module.Connection(id='c1', person=person)
            for index in range(hub_module.QUEUE_LIMIT):
                conn.push({'t': 'cursor', 'n': index}, droppable=True)
            self.assertTrue(conn.queue.full())
            conn.push({'t': 'change'})  # not droppable: too far behind, so the connection closes
            self.assertEqual(conn.closing, 1013)
            self.assertIsNone(await asyncio.wait_for(conn.queue.get(), timeout=1))
        asyncio.run(scenario())
