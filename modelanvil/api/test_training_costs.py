"""Training time and cost: hourly price per worker pool, applied to each run's wall-clock time."""
from datetime import timedelta
from types import SimpleNamespace

from django.test import TestCase
from django.utils import timezone
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.jobs.models import WorkerPool
from modelanvil.runners.training import economics

PATH = '/api/v1/compute-prices/'


class ComputePriceTests(TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(slug='costs', name='Costs')
        team = Team.objects.create(tenant_id=self.tenant.pk, slug='team', name='Team')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug='one', name='One')
        self.pool = WorkerPool.all_objects.create(tenant_id=self.tenant.pk, name='GPU box')
        self.manager, self.engineer = self.client_for(Role.MANAGER), self.client_for(Role.ENGINEER)

    def client_for(self, role):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=self.project, name=f'k-{role}', role=role, secret_hash=hashed)
        client = APIClient(); client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret)
        return client

    def test_set_and_list_prices_with_roles_and_validation(self):
        self.assertEqual(self.engineer.get(PATH).json()['results'], [{'pool': self.pool.pk, 'pool_name': 'GPU box', 'price': None}])
        self.assertEqual(self.engineer.post(PATH, {'pool': self.pool.pk, 'price_per_hour': 1.2}, format='json').status_code, 403)
        created = self.manager.post(PATH, {'pool': self.pool.pk, 'price_per_hour': '1.20', 'currency': 'usd'}, format='json')
        self.assertEqual(created.status_code, 201, created.content)
        self.assertEqual((created.json()['price']['price_per_hour'], created.json()['price']['currency']), (1.2, 'USD'))
        self.manager.post(PATH, {'pool': self.pool.pk, 'price_per_hour': 2}, format='json')
        self.assertEqual(self.engineer.get(PATH).json()['results'][0]['price']['price_per_hour'], 2.0)
        for body in ({'pool': self.pool.pk, 'price_per_hour': -1}, {'pool': self.pool.pk, 'price_per_hour': 'cheap'},
                     {'pool': self.pool.pk, 'price_per_hour': 1, 'currency': 'dollars'}, {'pool': 999, 'price_per_hour': 1},
                     {'pool': self.pool.pk, 'price_per_hour': 1, 'surprise': 1}):
            with self.subTest(body=body):
                self.assertEqual(self.manager.post(PATH, body, format='json').status_code, 400)

    def test_runs_are_costed_at_the_price_in_effect_when_they_started(self):
        started = timezone.now() - timedelta(hours=2)
        economics.set_price(tenant=self.tenant.pk, pool_id=self.pool.pk, price='0.75', currency='USD', actor='t')  # first price covers earlier runs
        economics.set_price(tenant=self.tenant.pk, pool_id=self.pool.pk, price='1.50', currency='USD', actor='t')
        run = SimpleNamespace(tenant_id=self.tenant.pk, pool_id=self.pool.pk, status='completed', current_step=300, total_steps=300,
            started_at=started, completed_at=started + timedelta(minutes=40), hardware_config={'execution_mode': 'worker'},
            metrics_log=[{'engine_wall_seconds': 1000.0, 'training_pairs': 50000}, {'engine_wall_seconds': 800.0, 'training_pairs': 40000}])
        # The 1.50 change came after the run started, so the run keeps the first price.
        self.assertEqual(economics.run_economics(run)['cost'], 0.5)
        now = timezone.now()
        later = SimpleNamespace(**{**run.__dict__, 'started_at': now, 'completed_at': now + timedelta(minutes=40)})
        value = economics.run_economics(later)
        self.assertEqual((value['cost'], value['currency'], value['wall_seconds']), (1.0, 'USD', 2400.0))
        self.assertEqual(value['tokens_per_second'], 50.0)
        self.assertEqual(value['seconds_per_step'], 8.0)
        synthetic = economics.run_economics(SimpleNamespace(**{**later.__dict__, 'hardware_config': {'execution_mode': 'simulation'}}))
        self.assertEqual((synthetic['cost'], synthetic['cost_note']), (None, 'Synthetic runs use no compute.'))

    def test_estimated_cost_needs_wall_time_and_a_price(self):
        self.assertFalse(economics.estimated_cost(3600, self.tenant.pk, self.pool.pk)[0]['known'])
        economics.set_price(tenant=self.tenant.pk, pool_id=self.pool.pk, price='3', currency='EUR', actor='t')
        self.assertEqual(economics.estimated_cost(1800, self.tenant.pk, self.pool.pk), ({'known': True, 'value': 1.5, 'reason': ''}, 'EUR'))
