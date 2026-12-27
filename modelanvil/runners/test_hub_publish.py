"""Publishing a finished fine-tune with the connected account: owner checks, private by default, narrow uploader."""
import importlib.util
import json
from contextlib import contextmanager
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from django.test import TestCase, override_settings

from modelanvil.runners import hub_publish

WORKER = Path(__file__).resolve().parent / 'training' / 'hub_publish_worker.py'
spec = importlib.util.spec_from_file_location('hub_publish_worker', WORKER)
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)


def request(method, url, body=None):
    import httpx
    return httpx.Request(method, url, headers={'Authorization': 'Bearer hf_secret', 'Cookie': 'x=1'},
                         content=json.dumps(body).encode() if body is not None else None)


class GuardTests(TestCase):
    def setUp(self):
        self.guard = worker.make_guard('nir/support-slm')

    def test_hub_reads_and_the_repos_own_upload_calls_pass(self):
        for method, url in [('GET', 'https://huggingface.co/api/whoami-v2'), ('POST', 'https://huggingface.co/api/models/nir/support-slm/preupload/main'),
                            ('POST', 'https://huggingface.co/api/models/nir/support-slm/commit/main'),
                            ('POST', 'https://huggingface.co/nir/support-slm.git/info/lfs/objects/batch')]:
            self.guard(request(method, url))
        self.guard(request('POST', 'https://huggingface.co/api/repos/create', {'name': 'support-slm', 'organization': 'nir', 'private': True, 'type': 'model'}))

    def test_other_repos_and_destructive_calls_are_refused(self):
        for method, url, body in [('POST', 'https://huggingface.co/api/models/nir/other/commit/main', None),
                                  ('DELETE', 'https://huggingface.co/api/repos/delete', None),
                                  ('PUT', 'https://huggingface.co/api/models/nir/support-slm/settings', None),
                                  ('POST', 'https://huggingface.co/api/repos/create', {'name': 'other', 'organization': 'nir'}),
                                  ('PUT', 'https://evil.example/upload', None), ('GET', 'http://huggingface.co/api/whoami-v2', None)]:
            with self.assertRaises(worker.Refused, msg=url):
                self.guard(request(method, url, body))

    def test_storage_uploads_never_carry_the_token(self):
        upload = request('PUT', 'https://hf-hub-lfs-us-east-1.s3-accelerate.amazonaws.com/repos/abc?X-Amz-Signature=1')
        self.guard(upload)
        self.assertNotIn('Authorization', upload.headers)
        self.assertNotIn('Cookie', upload.headers)


@override_settings(MODELANVIL_HUB_TOKENS={}, MODELANVIL_HUB_PUBLISH_ORIGINS=[])
class PublishTests(TestCase):
    def setUp(self):
        from modelanvil.identity.models import Project, Team, Tenant
        from modelanvil.runners.hub_accounts import encrypt_token
        from modelanvil.runners.models import HubCredential
        self.tenant = Tenant.objects.create(slug='pub', name='Pub')
        team = Team.objects.create(tenant_id=self.tenant.pk, slug='t', name='T')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug='p', name='P')
        self.credential = HubCredential.all_objects.create(tenant_id=self.tenant.pk, project=self.project, token_ciphertext=encrypt_token('hf_' + 'x' * 30),
            token_hint='xxxx', username='nir', organizations=['acme'], token_role='write')
        self.saved = []
        self.run = SimpleNamespace(tenant_id=self.tenant.pk, project_id=self.project.pk, status='completed', name='Support SLM v2',
            hardware_config={'execution_mode': 'worker'}, run_id='0190-run', recipe_type='lora_adapter', total_steps=120,
            dataset_manifest_digest='d' * 64, dataset_revision=SimpleNamespace(revision_no=3, metadata={}, dataset=SimpleNamespace(name='Support chats')),
            output_model_version=None, checkpoints=SimpleNamespace(get=lambda step: 'checkpoint'), save=lambda **kw: self.saved.append(kw))
        policy = patch('modelanvil.core.privacy.project_policy', return_value={'offline': False, 'acquisition_origins': ['https://huggingface.co']})
        policy.start(); self.addCleanup(policy.stop)

    def test_eligibility_suggests_a_repo_and_explains_blockers(self):
        status = hub_publish.eligibility(self.run)
        self.assertEqual((status['can_publish'], status['suggested_repo'], status['owners']), (True, 'nir/Support-SLM-v2', ['nir', 'acme']))
        self.credential.token_role = 'read'; self.credential.save()
        self.assertIn('can only read', hub_publish.eligibility(self.run)['reasons'][0])

    def test_owner_must_be_the_account_or_an_org(self):
        with self.assertRaisesRegex(hub_publish.PublishRefused, 'your own account'):
            hub_publish.publish_run(self.run, 'someone-else/model')
        with self.assertRaisesRegex(hub_publish.PublishRefused, 'owner/name'):
            hub_publish.publish_run(self.run, 'not a repo')

    def test_publish_stages_files_writes_a_card_and_records_the_receipt(self):
        seen = {}

        @contextmanager
        def staged(files, tenant, project):
            with tempfile.TemporaryDirectory() as folder:
                for name in files:
                    (Path(folder) / name).write_bytes(b'w')
                yield Path(folder)
        module = SimpleNamespace(staged_files=staged, __file__=str(WORKER))
        bundle = {'files': {'model.safetensors': {}, 'config.json': {}, 'optimizer.safetensors': {}},
                  'source': {'repo_id': 'HuggingFaceTB/SmolLM2-135M-Instruct', 'revision': 'r' * 40, 'license': 'Apache-2.0'}}

        def run_worker(req):
            folder = Path(req['path'])
            seen['files'] = sorted(p.name for p in folder.iterdir())
            seen['card'] = (folder / 'README.md').read_text()
            seen['request'] = {k: v for k, v in req.items() if k != 'path'}
            return {'repo_id': req['repo_id'], 'revision': 'c' * 40, 'url': 'https://huggingface.co/acme/support', 'private': True,
                    'created': True, 'files': [{'name': n, 'byte_size': 1} for n in seen['files']]}
        with patch('modelanvil.runners.training.registry.runtime_for_run', return_value=module), \
             patch('modelanvil.runners.training.registry.checkpoint_bundle', return_value=bundle), \
             patch('modelanvil.runners.hub_publish._run_worker', side_effect=run_worker), \
             patch('modelanvil.core.models.record_audit') as audit:
            receipt = hub_publish.publish_run(self.run, 'acme/support', actor='')
        self.assertEqual(receipt['revision'], 'c' * 40)
        self.assertNotIn('optimizer.safetensors', seen['files'])
        self.assertTrue({'README.md', 'modelanvil-provenance.json', 'model.safetensors', 'config.json'} <= set(seen['files']))
        self.assertIn('base_model: HuggingFaceTB/SmolLM2-135M-Instruct', seen['card'])
        self.assertTrue(seen['request']['private'])
        self.assertEqual(self.run.hardware_config['hub_publications'][-1]['repo_id'], 'acme/support')
        self.assertNotIn('hf_', json.dumps(audit.call_args.kwargs['input_snapshot']))

    def test_worker_refusals_are_relayed_but_other_errors_are_not(self):
        failed = SimpleNamespace(returncode=1, stdout='', stderr='Traceback... Authorization: Bearer hf_secret\nRefused: That repository already exists and is public.')
        with patch('subprocess.run', return_value=failed):
            with self.assertRaisesRegex(hub_publish.PublishRefused, 'already exists and is public'):
                hub_publish._run_worker({})
        leaked = SimpleNamespace(returncode=1, stdout='', stderr='Bearer hf_secret')
        with patch('subprocess.run', return_value=leaked):
            with self.assertRaises(hub_publish.PublishRefused) as caught:
                hub_publish._run_worker({})
        self.assertNotIn('hf_secret', str(caught.exception))


@override_settings(ALLOWED_HOSTS=['testserver'])
class PublishApiTests(TestCase):
    def test_roles_and_missing_runs(self):
        import uuid
        from rest_framework.test import APIClient
        from modelanvil.core.tenancy import reset_context
        from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
        self.addCleanup(reset_context)
        tenant = Tenant.objects.create(slug='api', name='API')
        team = Team.objects.create(tenant_id=tenant.pk, slug='t', name='T')
        project = Project.objects.create(tenant_id=tenant.pk, team=team, slug='p', name='P')
        def client(role):
            secret, hashed = generate_api_key()
            ApiKey.objects.create(tenant=tenant, project=project, name=f'k-{role}', role=role, secret_hash=hashed)
            c = APIClient(); c.credentials(HTTP_AUTHORIZATION='Bearer ' + secret); return c
        path = f'/api/v1/training-runs/{uuid.uuid4()}/hub-publish/'
        self.assertEqual(client(Role.VIEWER).post(path, {'repo_id': 'nir/x'}, format='json').status_code, 403)
        self.assertEqual(client(Role.VIEWER).get(path).status_code, 404)
        self.assertEqual(client(Role.ADMIN).post(path, {'repo_id': 'nir/x'}, format='json').status_code, 404)
