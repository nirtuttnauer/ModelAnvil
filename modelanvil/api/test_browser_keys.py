"""A key a person connects in the browser lives in a protected cookie; apps and agents keep using the header."""
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.identity import browser_keys
from modelanvil.identity.models import ApiKey, Membership, Project, Role, Team, Tenant, User, generate_api_key


class BrowserKeyFixture(TestCase):
    def setUp(self):
        self.client = APIClient(enforce_csrf_checks=True)
        self.first, self.key = self.workspace('one', Role.ENGINEER)
        self.second, self.other = self.workspace('two', Role.OWNER)

    def workspace(self, slug, role):
        tenant = Tenant.objects.create(slug=slug, name=slug)
        Project.all_objects.create(tenant_id=tenant.pk, slug='p', name=f'Project {slug}', team=Team.all_objects.create(tenant_id=tenant.pk, slug='t', name='T'))
        user = User.objects.create_user(f'{slug}@example.invalid', 'a-long-testing-password-1!')
        Membership.objects.create(tenant=tenant, user=user, role=Role.OWNER)
        secret, digest = generate_api_key()
        ApiKey.objects.create(tenant=tenant, name=f'{slug} key', secret_hash=digest, role=role, created_by=user)
        return tenant, secret

    def connect(self, secret):
        return self.client.post('/api/v1/accounts/key/', {}, format='json', HTTP_AUTHORIZATION=f'Bearer {secret}')

    def csrf(self):
        return {'HTTP_X_CSRFTOKEN': self.client.cookies['csrftoken'].value}

    def organization(self, workspace=None):
        headers = {'HTTP_X_WORKSPACE': str(workspace)} if workspace else {}
        return self.client.get('/api/v1/tenants/', **headers).data['results'][0]['tenant_id']

    def cookie(self):
        return self.client.cookies['modelanvil_keys_0']


class BrowserKeyTests(BrowserKeyFixture):
    def test_the_key_moves_into_a_cookie_that_scripts_cannot_read(self):
        answer = self.connect(self.key)
        self.assertEqual((answer.status_code, answer.data), (200, {'token': f'key:{self.first.pk}'}))
        self.assertNotIn(self.key, answer.content.decode())
        cookie = self.cookie()
        self.assertTrue(cookie['httponly'])
        self.assertEqual((cookie['samesite'], cookie['path']), ('Strict', '/api/v1/'))
        self.assertEqual(self.organization(), str(self.first.pk))
        status = self.client.get('/api/v1/accounts/status/').data
        self.assertEqual((status['token'], status['authenticated']), (f'key:{self.first.pk}', False))

    def test_a_change_from_another_site_is_refused(self):
        self.connect(self.key)
        project = {'name': 'From elsewhere', 'slug': 'elsewhere'}
        url = '/api/v1/datasets/'
        self.assertEqual(self.client.post(url, project, format='json').status_code, 403)
        self.assertEqual(self.client.post(url, project, format='json', HTTP_X_CSRFTOKEN='a' * 32).status_code, 403)
        self.assertEqual(self.client.post(url, project, format='json', HTTP_ORIGIN='https://elsewhere.example', **self.csrf()).status_code, 403)
        self.assertNotEqual(self.client.post(url, project, format='json', **self.csrf()).status_code, 403)
        self.assertEqual(self.client.post('/api/v1/accounts/signout/', {}, format='json').status_code, 403)

    def test_apps_and_agents_use_the_header_without_a_csrf_token(self):
        app = APIClient(enforce_csrf_checks=True)
        answer = app.post('/api/v1/api-keys/', {'name': 'From an app', 'role': 'viewer'}, format='json', HTTP_AUTHORIZATION=f'Bearer {self.other}')
        self.assertEqual(answer.status_code, 201, answer.data)
        self.connect(self.key)
        self.assertEqual(self.client.get('/api/v1/tenants/', HTTP_AUTHORIZATION=f'Bearer {self.other}').data['results'][0]['tenant_id'], str(self.second.pk),
                         'the header wins over the cookie')

    def test_the_key_keeps_its_own_role(self):
        self.connect(self.key)
        self.assertEqual(self.client.get('/api/v1/accounts/access/').data['role'], 'engineer', "not the role of the owner who made it")

    def test_two_tabs_can_show_two_workspaces(self):
        self.connect(self.key); self.connect(self.other)
        self.assertEqual(self.organization(self.first.pk), str(self.first.pk))
        self.assertEqual(self.organization(self.second.pk), str(self.second.pk))
        self.assertEqual(self.organization(), str(self.second.pk), 'the newest is the default')
        stranger = Tenant.objects.create(slug='three', name='three')
        for wanted in (str(stranger.pk), 'nonsense'):
            self.assertEqual(self.client.get('/api/v1/tenants/', HTTP_X_WORKSPACE=wanted).status_code, 401, 'never another workspace instead')

    def test_the_page_learns_every_connected_workspace_and_no_key(self):
        def listed():
            answer = self.client.get('/api/v1/accounts/status/')
            self.assertNotIn('mkv_', answer.content.decode())
            return [(row['token'], row['tenant_id']) for row in answer.data['workspaces']]
        self.assertEqual(listed(), [])
        self.connect(self.key); self.connect(self.other)
        one, two = str(self.first.pk), str(self.second.pk)
        self.assertEqual(listed(), [(f'key:{two}', two), (f'key:{one}', one)])
        ApiKey.objects.filter(name='one key').update(is_active=False)
        self.assertEqual(listed(), [(f'key:{two}', two)])
        self.client.post('/api/v1/accounts/signin/', {'email': 'two@example.invalid', 'password': 'a-long-testing-password-1!'}, format='json', **self.csrf())
        self.assertIn(('session', two), listed())
        # The account keeps its own workspace beside keys of others, also when the last key has ended.
        ApiKey.objects.filter(name='one key').update(is_active=True)
        self.connect(self.key)
        self.client.post('/api/v1/accounts/signin/', {'email': 'two@example.invalid', 'password': 'a-long-testing-password-1!'}, format='json', **self.csrf())
        for ended in (False, True):
            ApiKey.objects.filter(name='one key').update(is_active=not ended)
            self.client.cookies['modelanvil_keys_0'] = f'{self.other}.{self.key}'
            self.assertEqual(listed(), [(f'key:{two}', two), *([] if ended else [(f'key:{one}', one)]), ('session', two)])

    def test_an_account_and_a_key_side_by_side(self):
        self.client.get('/api/v1/accounts/status/')
        self.client.post('/api/v1/accounts/signin/', {'email': 'two@example.invalid', 'password': 'a-long-testing-password-1!'}, format='json', **self.csrf())
        self.assertEqual(self.client.get('/api/v1/accounts/status/').data['token'], 'session')
        self.connect(self.key)
        self.assertEqual(self.organization(self.first.pk), str(self.first.pk))
        self.assertEqual(self.organization('account'), str(self.second.pk))

    def test_signing_out_forgets_the_key_here_and_leaves_it_working_elsewhere(self):
        self.connect(self.key)
        self.assertEqual(self.client.post('/api/v1/accounts/signout/', {}, format='json', **self.csrf()).status_code, 204)
        self.assertEqual(self.client.get('/api/v1/tenants/').status_code, 401)
        self.assertEqual(APIClient().get('/api/v1/tenants/', HTTP_AUTHORIZATION=f'Bearer {self.key}').status_code, 200)

    def test_a_removed_key_leaves_the_browser_and_does_not_lock_the_person_in(self):
        self.connect(self.other); self.connect(self.key)
        ApiKey.objects.filter(name='one key').update(is_active=False)
        self.assertEqual(self.client.get('/api/v1/tenants/').status_code, 401)
        self.assertEqual(self.client.get('/api/v1/accounts/status/').data['token'], f'key:{self.second.pk}')
        self.assertNotIn(self.key, self.cookie().value)
        self.assertEqual(self.client.post('/api/v1/accounts/signout/', {}, format='json', **self.csrf()).status_code, 204)

    def test_installations_on_other_ports_keep_their_own_cookie(self):
        self.client.post('/api/v1/accounts/key/', {}, format='json', HTTP_AUTHORIZATION=f'Bearer {self.key}', HTTP_HOST='localhost:5190')
        self.assertIn('modelanvil_keys_5190', self.client.cookies)
        self.assertEqual(self.client.get('/api/v1/tenants/', HTTP_HOST='localhost:5190').status_code, 200)
        self.assertEqual(self.client.get('/api/v1/tenants/', HTTP_HOST='localhost:47860').status_code, 401)

    def test_a_worker_credential_or_nothing_cannot_be_connected(self):
        self.assertEqual(self.client.post('/api/v1/accounts/key/', {}, format='json').status_code, 401)
        self.assertEqual(self.connect('mkv_unknown-key').status_code, 401)

    @override_settings(DEBUG=False, MODELANVIL_DESKTOP=False)
    def test_a_server_marks_the_cookie_secure(self):
        self.connect(self.key)
        self.assertTrue(self.cookie()['secure'])


@override_settings(MODELANVIL_DESKTOP=True, DEBUG=False)
class DesktopSignInTests(BrowserKeyFixture):
    def open(self, ticket):
        return self.client.get('/api/v1/desktop/sign-in/', {'ticket': ticket})

    def test_the_window_is_signed_in_once_per_ticket(self):
        ticket = browser_keys.new_ticket(self.key)
        answer = self.open(ticket)
        self.assertEqual((answer.status_code, answer['Location']), (302, '/'))
        self.assertFalse(self.cookie()['secure'], 'the app serves plain HTTP on this computer')
        self.assertEqual(self.organization(), str(self.first.pk))
        self.client.cookies.clear()
        self.assertEqual(self.open(ticket).status_code, 302)
        self.assertEqual(self.client.get('/api/v1/tenants/').status_code, 401)

    def test_a_workspace_the_person_connected_stays_open(self):
        self.connect(self.other)
        self.open(browser_keys.new_ticket(self.key))
        self.assertEqual(self.organization(self.second.pk), str(self.second.pk))
        self.assertEqual(self.organization(self.first.pk), str(self.first.pk))

    @override_settings(MODELANVIL_DESKTOP=False)
    def test_a_server_has_no_such_page(self):
        self.assertEqual(self.open(browser_keys.new_ticket(self.key)).status_code, 404)
