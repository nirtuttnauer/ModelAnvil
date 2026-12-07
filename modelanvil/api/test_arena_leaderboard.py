"""The leaderboard counts only revealed votes the caller can see, oriented by the A/B shuffle."""
from django.test import TestCase
from django.utils import timezone
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context, set_active_tenant
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners.models import ChatComparison, InferenceRequest, Model, ModelVersion, TokenizerVersion
from modelanvil.runners.training.runtime import RUNTIME_ID


class ArenaLeaderboardApiTests(TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(slug='arena', name='Arena')
        set_active_tenant(self.tenant.pk)
        team = Team.objects.create(tenant_id=self.tenant.pk, slug='team', name='Team')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug='one', name='One')
        self.other = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug='two', name='Two')
        self.tokenizer = TokenizerVersion.objects.create(tenant_id=self.tenant.pk, project=self.project, name='T', vocabulary_size=4, compatibility={})
        self.base, self.tuned = self.version('Base'), self.version('Tuned')
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=self.project, name='local', role=Role.ADMIN, secret_hash=hashed)
        self.client = APIClient(); self.client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret)

    def version(self, name, project=None):
        project = project or self.project
        parent = Model.objects.create(tenant_id=self.tenant.pk, project=project, name=name)
        return ModelVersion.objects.create(tenant_id=self.tenant.pk, project=project, model=parent, revision_no=1,
            tokenizer=self.tokenizer, architecture_ref=RUNTIME_ID, artifact_manifest_id='unused', metadata={})

    def battle(self, first, second, vote, first_is_a=True, project=None):
        project = project or self.project
        request = lambda version: InferenceRequest.objects.create(tenant_id=self.tenant.pk, project=project, model_version=version,
            principal_id='1', input_digest='x', status='completed')
        return ChatComparison.objects.create(tenant_id=self.tenant.pk, project=project, first_request=request(first), second_request=request(second),
            first_text='a', second_text='b', first_is_a=first_is_a, vote=vote, voted_at=timezone.now() if vote else None)

    def test_votes_are_oriented_counted_and_scoped(self):
        self.battle(self.base, self.tuned, 'B')                     # A is base, so tuned wins
        self.battle(self.base, self.tuned, 'A', first_is_a=False)   # A is tuned, so tuned wins
        self.battle(self.base, self.tuned, 'tie')
        self.battle(self.base, self.tuned, '')                      # not voted yet: hidden
        outsider = self.version('Elsewhere', self.other)
        self.battle(outsider, self.version('Elsewhere 2', self.other), 'A', project=self.other)
        set_active_tenant(None)
        response = self.client.get('/api/v1/chat-comparisons/leaderboard/')
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(response.data['votes'], 3)
        top, bottom = response.data['models']
        self.assertEqual((top['name'], top['wins'], top['ties'], top['losses']), ('Tuned', 2, 1, 0))
        self.assertEqual((bottom['name'], bottom['wins'], bottom['losses']), ('Base', 0, 2))
        self.assertGreater(top['rating'], bottom['rating'])
        self.assertEqual(top['win_rate'], round(2.5 / 3, 4))
