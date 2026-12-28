"""The Advanced choice follows the person, and starts on only for people who already used an Advanced tool."""
import uuid

from django.core.cache import cache
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.builds.models import ModelBuild
from modelanvil.core.models import AuditEvent
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, User, generate_api_key

URL = '/api/v1/accounts/preferences/'
ACCOUNT = {'email': 'person@example.invalid', 'password': 'person-testing-password-937!'}


@override_settings(MODELANVIL_SELF_SERVICE_ACCOUNTS=True)
class AccountPreferencesTests(TestCase):
    def setUp(self):
        reset_context()
        cache.clear()
        self.browser = self.client_for('signup')
        self.user = User.objects.get()
        self.project = Project.all_objects.get()

    def client_for(self, action):
        client = APIClient(enforce_csrf_checks=True)
        client.get('/api/v1/accounts/status/')
        response = client.post(f'/api/v1/accounts/{action}/', ACCOUNT, format='json', HTTP_X_CSRFTOKEN=client.cookies['csrftoken'].value)
        self.assertEqual(response.status_code, 200, response.data)
        return client

    def choose(self, client, value):
        return client.patch(URL, {'advanced_tools': value}, format='json', HTTP_X_CSRFTOKEN=client.cookies['csrftoken'].value)

    def before_the_upgrade(self):
        User.objects.update(advanced_tools=None)

    def record(self, resource, *, resource_id=None, **snapshot):
        AuditEvent.all_objects.create(tenant_id=self.project.tenant_id, action='create', resource_type=resource, resource_id=resource_id,
                                      actor_kind='api_key', actor_id=ApiKey.objects.filter(created_by=self.user).first().pk, input_snapshot=snapshot)

    def used(self):
        return self.browser.get(URL).data['used_advanced_tools']

    def test_a_new_person_starts_without_advanced_tools(self):
        self.assertEqual(self.browser.get(URL).data, {'saved_in': 'account', 'advanced_tools': False, 'used_advanced_tools': None})

    def test_the_choice_follows_the_person_to_another_browser(self):
        self.assertTrue(self.choose(self.browser, True).data['advanced_tools'])
        other = self.client_for('signin')
        self.assertTrue(other.get(URL).data['advanced_tools'])
        self.assertFalse(self.choose(other, False).data['advanced_tools'])
        self.assertFalse(self.browser.get(URL).data['advanced_tools'])

    def test_an_older_account_is_told_whether_it_used_one(self):
        self.before_the_upgrade()
        self.assertEqual(self.browser.get(URL).data, {'saved_in': 'account', 'advanced_tools': None, 'used_advanced_tools': False})
        self.record('dataset')
        self.record('labeling_campaign', onboarding_sample=True)
        self.assertFalse(self.used())
        self.record('budget_policy')
        self.assertTrue(self.used())

    def test_a_run_of_a_build_does_not_count_and_a_run_of_your_own_does(self):
        self.before_the_upgrade()
        built, own = uuid.uuid4(), uuid.uuid4()
        ModelBuild.all_objects.create(tenant_id=self.project.tenant_id, project=self.project, name='sorter', spec={}, training_run=str(built))
        self.record('training_run', resource_id=built)
        self.assertFalse(self.used())
        self.record('training_run', resource_id=own)
        self.assertTrue(self.used())

    def test_an_api_key_leaves_the_choice_to_the_browser(self):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant_id=self.project.tenant_id, name='Program', role='owner', secret_hash=hashed)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
        self.assertEqual(client.get(URL).data, {'saved_in': 'browser', 'advanced_tools': None, 'used_advanced_tools': False})
        self.assertEqual(client.patch(URL, {'advanced_tools': True}, format='json').status_code, 403)

    def test_only_yes_or_no_is_saved_and_only_when_signed_in(self):
        self.assertEqual(self.choose(self.browser, 'perhaps').status_code, 400)
        self.assertIn(APIClient().get(URL).status_code, (401, 403))
