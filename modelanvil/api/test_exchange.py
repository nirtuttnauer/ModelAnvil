"""Private model exchange: sharing, adopting, withdrawing, the flag, and organization boundaries."""
from django.test import override_settings

from modelanvil.api.test_passports import PassportFixture
from modelanvil.identity.models import ApiKey, Project, ProjectGrant, Role, Team, generate_api_key, get_accessible_queryset
from modelanvil.runners.models import ExchangeAdoption, ExchangeListing, ModelVersion


@override_settings(ALLOWED_HOSTS=['testserver'], MODELANVIL_EXPERIMENTAL_EXCHANGE=True)
class ExchangeTests(PassportFixture):
    """Reuses the passport fixture: project "Passports" trained triage r2; project "Support" wants to reuse it."""

    def setUp(self):
        super().setUp()
        t = self.one.tenant_id
        self.child.project = self.project
        self.child.save()
        # Everything the run made belongs to its project, so other projects cannot see it until they adopt it.
        from modelanvil.runners.models import Model, TokenizerVersion
        Model.objects.filter(pk=self.triage.pk).update(project=self.project)
        ModelVersion.objects.filter(pk=self.output.pk).update(project=self.project)
        TokenizerVersion.objects.filter(pk=self.tokenizer.pk).update(project=self.project)
        team = Team.objects.create(tenant_id=t, name='Support team', slug='support-team')
        self.other = Project.objects.create(tenant_id=t, team=team, name='Support', slug='support')
        self.mine = {**self.auth, 'HTTP_X_PROJECT_ID': str(self.project.pk)}
        self.theirs = {**self.auth, 'HTTP_X_PROJECT_ID': str(self.other.pk)}

    def share(self, headers=None, **body):
        return self.client.post('/api/v1/exchange/listings/', {'training_run': str(self.child.run_id), **body}, format='json', **(headers or self.mine))

    def act(self, listing, action, headers):
        return self.client.post(f"/api/v1/exchange/listings/{listing}/{action}/", {}, format='json', **headers)

    def test_share_list_adopt_and_release(self):
        shared = self.share(summary='Ticket router for the support inbox')
        self.assertEqual(shared.status_code, 201, shared.content)
        listing = shared.json()
        self.assertTrue(listing['mine'])
        self.assertTrue(listing['signature']['valid'])
        self.assertEqual(listing['highlights']['score']['value'], 0.9)
        self.assertEqual(listing['highlights']['base_model'], 'triage r1')

        seen = self.client.get('/api/v1/exchange/', **self.theirs).json()
        self.assertTrue(seen['enabled'])
        row = seen['listings'][0]
        self.assertEqual((row['model']['name'], row['mine'], row['adopted_here']), ('triage', False, False))
        self.assertEqual(row['summary'], 'Ticket router for the support inbox')

        def visible():
            return get_accessible_queryset(ModelVersion, project_id=self.other.pk, tenant_id=self.one.tenant_id).filter(pk=self.output.pk).exists()
        self.assertFalse(visible())
        adopted = self.act(listing['id'], 'adopt', self.theirs)
        self.assertEqual(adopted.status_code, 200, adopted.content)
        self.assertTrue(adopted.json()['adopted_here'])
        self.assertEqual(adopted.json()['adoptions'], 1)
        self.assertTrue(visible())
        listed = self.client.get('/api/v1/model-versions/', **self.theirs).json()
        rows = listed['results'] if isinstance(listed, dict) else listed
        self.assertIn(str(self.output.model_version_id), {str(row.get('model_version_id') or row.get('id')) for row in rows})
        self.assertEqual(set(ProjectGrant.objects.filter(granted_to_project=self.other).values_list('role', flat=True)), {Role.VIEWER})

        self.assertEqual(self.act(listing['id'], 'release', self.theirs).status_code, 200)
        self.assertFalse(visible())
        self.assertFalse(ProjectGrant.objects.filter(granted_to_project=self.other).exists())

    def test_owner_cannot_adopt_and_others_cannot_withdraw(self):
        listing = self.share().json()['id']
        self.assertEqual(self.act(listing, 'adopt', self.mine).status_code, 409)
        self.assertEqual(self.act(listing, 'withdraw', self.theirs).status_code, 409)
        self.assertEqual(self.act(listing, 'withdraw', self.mine).status_code, 200)
        self.assertEqual(self.client.get('/api/v1/exchange/', **self.theirs).json()['listings'], [])

    def test_withdraw_and_share_need_the_owner_project(self):
        listing = self.share().json()['id']
        self.assertEqual(self.share(headers=self.auth).status_code, 409)
        self.assertEqual(self.act(listing, 'withdraw', self.auth).status_code, 409)
        self.assertEqual(self.client.get('/api/v1/exchange/', **self.theirs).json()['listings'][0]['id'], listing)

    def test_releasing_one_model_keeps_what_another_adopted_model_needs(self):
        ModelVersion.objects.filter(pk=self.parent_output.pk).update(project=self.project)
        self.parent.project = self.project
        self.parent.save()
        newer = self.share().json()['id']
        older = self.client.post('/api/v1/exchange/listings/', {'training_run': str(self.parent.run_id)}, format='json', **self.mine)
        self.assertEqual(older.status_code, 201, older.content)
        self.act(newer, 'adopt', self.theirs)
        self.act(older.json()['id'], 'adopt', self.theirs)
        self.assertEqual(self.act(newer, 'release', self.theirs).status_code, 200)
        kinds = set(ProjectGrant.objects.filter(granted_to_project=self.other).values_list('resource_type', flat=True))
        self.assertEqual(kinds, {'modelversion', 'model', 'tokenizerversion', 'trainingrun'})
        # The older model's own run stays readable; the released model's run does not.
        runs = set(ProjectGrant.objects.filter(granted_to_project=self.other, resource_type='trainingrun').values_list('resource_id', flat=True))
        self.assertEqual(runs, {self.parent.run_id})
        self.assertFalse(ProjectGrant.objects.filter(granted_to_project=self.other, resource_type='modelversion',
                                                     resource_id=self.output.model_version_id).exists())

    def test_stopping_removes_only_the_grants_the_adoption_made(self):
        from modelanvil.runners.models import Model
        Model.objects.filter(pk=self.triage.pk).update(project=self.project)
        by_hand = ProjectGrant.objects.create(tenant_id=self.one.tenant_id, project=self.project, granted_to_project=self.other,
                                              resource_type='model', resource_id=self.triage.model_id, role=Role.VIEWER)
        listing = self.share().json()['id']
        self.act(listing, 'adopt', self.theirs)
        self.act(listing, 'release', self.theirs)
        self.assertEqual(list(ProjectGrant.objects.filter(granted_to_project=self.other)), [by_hand])

    def test_releasing_an_adoption_from_before_grants_were_recorded(self):
        listing = self.share().json()['id']
        self.act(listing, 'adopt', self.theirs)
        ExchangeAdoption.all_objects.filter(project=self.other).update(grants=[])
        self.assertTrue(ProjectGrant.objects.filter(granted_to_project=self.other).exists())
        self.assertEqual(self.act(listing, 'release', self.theirs).status_code, 200)
        self.assertFalse(ProjectGrant.objects.filter(granted_to_project=self.other).exists())

    def test_withdrawing_keeps_existing_users_and_resharing_carries_them_over(self):
        listing = self.share().json()['id']
        self.act(listing, 'adopt', self.theirs)
        self.act(listing, 'withdraw', self.mine)
        self.assertTrue(ProjectGrant.objects.filter(granted_to_project=self.other).exists())
        fresh = self.share().json()
        self.assertNotEqual(fresh['id'], listing)
        self.assertEqual(fresh['adoptions'], 1)
        self.assertEqual(ExchangeListing.objects.filter(withdrawn_at__isnull=True).count(), 1)
        self.assertEqual(ExchangeAdoption.objects.get().listing.listing_id.hex, fresh['id'].replace('-', ''))

    def test_another_project_cannot_share_a_run_it_cannot_see(self):
        self.assertEqual(self.share(self.theirs).status_code, 404)

    def test_viewers_can_browse_but_not_share(self):
        secret, digest = generate_api_key()
        ApiKey.objects.create(tenant=self.one, name='viewer', role=Role.VIEWER, secret_hash=digest)
        viewer = {'HTTP_AUTHORIZATION': f'Bearer {secret}', 'HTTP_X_PROJECT_ID': str(self.project.pk)}
        self.assertEqual(self.share(viewer).status_code, 403)
        self.assertEqual(self.client.get('/api/v1/exchange/', **viewer).status_code, 200)

    def test_other_organizations_never_see_listings(self):
        self.share()
        self.assertEqual(self.client.get('/api/v1/exchange/', **self.auth_two).json()['listings'], [])

    def test_unfinished_runs_are_refused_with_a_reason(self):
        self.child.status = 'running'
        self.child.save()
        response = self.share()
        self.assertEqual(response.status_code, 409)
        self.assertIn('finishes', response.json()['detail'])

    @override_settings(MODELANVIL_EXPERIMENTAL_EXCHANGE=False)
    def test_off_by_default(self):
        self.assertEqual(self.client.get('/api/v1/exchange/', **self.mine).json(), {'enabled': False, 'listings': []})
        self.assertEqual(self.share().status_code, 409)
        self.assertFalse(ExchangeListing.objects.exists())
