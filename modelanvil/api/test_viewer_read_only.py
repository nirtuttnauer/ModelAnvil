"""Every API write refuses a workspace viewer, and reviewers can only review.

The test walks every registered /api/v1/ route, so a new endpoint that forgets
its role check fails here instead of quietly letting a read-only teammate write.
"""
import re

from django.core.cache import cache
from django.test import TestCase, override_settings
from django.urls import URLResolver, get_resolver
from rest_framework.test import APIClient

from modelanvil.builds.models import ModelBuild
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Membership, Project, Team, Tenant, User, generate_api_key
from modelanvil.labeling.models import LabelItem, LabelRoom
from modelanvil.runners import model_spec

PLACEHOLDER = '00000000-0000-7000-8000-000000000000'
# Routes that do not use a workspace role at all: sign-in flows, worker-token
# endpoints, health probes and the anonymous product-activation beacon.
NOT_ROLE_GATED = {
    '/api/v1/accounts/invitations/accept/', '/api/v1/accounts/password-reset/', '/api/v1/accounts/password-reset/confirm/',
    '/api/v1/accounts/key/', '/api/v1/accounts/signin/', '/api/v1/accounts/signout/', '/api/v1/accounts/signup/', '/api/v1/activation/events/',
    # Each person's own choice of menu; it saves nothing for an API key and changes no workspace data.
    '/api/v1/accounts/preferences/',
    # The live channel ticket lets every teammate, viewers included, be seen and watch; it changes no data.
    '/api/v1/live/ticket/',
    '/api/v1/health/', '/api/v1/ready/', '/api/v1/workers/claim/', '/api/v1/workers/heartbeat/', '/api/v1/workers/result/',
    # A POST that only checks a passport's signature and stores nothing.
    '/api/v1/passports/verify/',
}
BUILD = f'/api/v1/model-builds/{PLACEHOLDER}/'
# Reviewing: a decision on an evaluation, and the blind test of a build that waits for approval.
REVIEWER_WRITES = {f'/api/v1/evaluation-runs/{PLACEHOLDER}/record-decision/',
                   f'{BUILD}approve/', f'{BUILD}test-cases/', f'{BUILD}test-cases/{PLACEHOLDER}/'}
# Labeling: answers, talking about them and the shared round. Opening a room or adding files is an engineer's.
REVIEWER_WRITES |= {f'/api/v1/labeling-items/{PLACEHOLDER}/{step}/' for step in ('answer', 'comments', 'decide', 'undecide')}
REVIEWER_WRITES |= {f'/api/v1/labeling-rooms/{PLACEHOLDER}/{step}/' for step in ('next', 'together', 'groups')}


def api_paths():
    def walk(patterns, prefix=''):
        for pattern in patterns:
            if isinstance(pattern, URLResolver):
                yield from walk(pattern.url_patterns, prefix + str(pattern.pattern))
            else:
                yield prefix + str(pattern.pattern)
    seen = set()
    for raw in walk(get_resolver().url_patterns):
        if 'format' in raw:
            continue
        path = '/' + re.sub(r'\^|\$', '', raw)
        path = re.sub(r'\(\?P<[^>]+>[^)]*\)|<[^>]+>', PLACEHOLDER, path).replace('/?', '/')
        path = path if path.endswith('/') else path + '/'
        if path.startswith('/api/v1/') and '(' not in path and path not in seen:
            seen.add(path)
            yield path


@override_settings(ALLOWED_HOSTS=['testserver'])
class ReadOnlyRoleTests(TestCase):
    def setUp(self):
        reset_context(); cache.clear()
        self.tenant = Tenant.objects.create(slug='read-only', name='Read only')
        team = Team.all_objects.create(tenant_id=self.tenant.pk, name='Team', slug='team')
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=team, name='Project', slug='project')
        # A build waiting for approval, so its routes answer about the role and not with "not found".
        case = {'id': 'c1', 'input': 'I was charged twice', 'expected': 'billing', 'target': 'billing', 'author': 'teacher'}
        spec = model_spec.draft('Sort support tickets into billing, bugs and other')['spec']
        ModelBuild.all_objects.create(tenant_id=self.tenant.pk, project=self.project, build_id=PLACEHOLDER, name='waiting', spec=spec,
                                      status='waiting', step='approve', test_cases=[case])
        room = LabelRoom.all_objects.create(tenant_id=self.tenant.pk, project=self.project, room_id=PLACEHOLDER, name='room', question='Which?',
                                            labels=['a', 'b'])
        LabelItem.all_objects.create(tenant_id=self.tenant.pk, room=room, item_id=PLACEHOLDER, number=1, kind='text', text='Hello', digest='0' * 64)

    def client_for(self, role):
        user = User.objects.create(email=f'{role}@example.invalid', name=role)
        Membership.objects.create(tenant=self.tenant, user=user, role=role)
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, role=role, created_by=user, name=role, secret_hash=hashed)
        client = APIClient(); client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret, HTTP_X_PROJECT_ID=str(self.project.pk))
        return client

    def writes_allowed(self, client):
        allowed = set()
        for path in api_paths():
            for method in ('post', 'put', 'patch', 'delete'):
                status = getattr(client, method)(path, {}, format='json').status_code
                if status not in (401, 403, 404, 405):
                    allowed.add(path)
        return allowed

    def test_viewer_cannot_write_anywhere(self):
        self.assertEqual(self.writes_allowed(self.client_for('viewer')) - NOT_ROLE_GATED, set())

    def test_viewer_cannot_update_an_api_key(self):
        viewer = self.client_for('viewer')
        target = ApiKey.objects.create(tenant=self.tenant, role='admin', name='target', secret_hash=generate_api_key()[1])
        response = viewer.patch(f'/api/v1/api-keys/{target.pk}/', {'role': 'owner'}, format='json')
        self.assertEqual(response.status_code, 403)
        target.refresh_from_db()
        self.assertEqual(target.role, 'admin')

    def test_admin_cannot_grant_a_role_above_their_own(self):
        admin = self.client_for('admin')
        target = ApiKey.objects.create(tenant=self.tenant, role='engineer', name='target', secret_hash=generate_api_key()[1])
        response = admin.patch(f'/api/v1/api-keys/{target.pk}/', {'role': 'owner'}, format='json')
        self.assertEqual(response.status_code, 400)
        target.refresh_from_db()
        self.assertEqual(target.role, 'engineer')

    def test_reviewer_writes_only_reviews(self):
        self.assertEqual(self.writes_allowed(self.client_for('reviewer')) - NOT_ROLE_GATED, REVIEWER_WRITES)

    def test_engineer_can_write_so_the_walk_reaches_real_endpoints(self):
        allowed = self.writes_allowed(self.client_for('engineer')) - NOT_ROLE_GATED
        self.assertIn('/api/v1/training-runs/', allowed)
        self.assertGreater(len(allowed), 50)
