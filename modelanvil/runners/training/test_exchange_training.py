"""Train on a model another project shared: real CPU training in project A, then in project B on top of it."""
import base64
import hashlib
import io
import json
import tempfile
import uuid

from django.conf import settings
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.artifacts.models import Artifact, Dataset
from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
from modelanvil.budgets.models import BudgetPolicy
from modelanvil.core.tenancy import set_active_tenant
from modelanvil.data.publication import publish_prepared_dataset
from modelanvil.identity.models import ApiKey, Project, ProjectGrant, Role, Team, Tenant, generate_api_key
from modelanvil.jobs.executor import execute_claim
from modelanvil.jobs.models import JobAttempt, Worker, WorkerPool, claim_job
from modelanvil.runners.models import Model, ModelVersion, RunnerManifest, TokenizerVersion, TrainingRun
from modelanvil.runners.training.engine import CausalTextModel, pack_safetensors
from modelanvil.runners.training.executor import training_worker_executor
from modelanvil.runners.training.runtime import CONTRACT_DIGEST, LIMITS, RUNTIME_ID, digest, runner_manifest


@override_settings(ALLOWED_HOSTS=['testserver'], MODELANVIL_EXPERIMENTAL_EXCHANGE=True)
class SharedModelSetup(TestCase):
    """Two projects in one organization, a tiny CPU base model in the first, and a local CPU worker."""

    def setUp(self):
        root = tempfile.TemporaryDirectory(); self.addCleanup(root.cleanup)
        override = override_settings(MODELANVIL={**settings.MODELANVIL, 'artifact_backend': 'filesystem', 'artifact_root': root.name})
        override.enable(); self.addCleanup(override.disable)
        self.tenant = Tenant.objects.create(slug='exchange-training', name='Exchange training')
        t = self.tenant.pk
        set_active_tenant(t); self.addCleanup(set_active_tenant, None)
        team = Team.objects.create(tenant_id=t, name='Team', slug='team')
        self.a = Project.objects.create(tenant_id=t, team=team, name='Owner', slug='owner')
        self.b = Project.objects.create(tenant_id=t, team=team, name='Reuser', slug='reuser')
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name='engineer', role=Role.ENGINEER, secret_hash=hashed)
        self.client = APIClient(); self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
        tokens = ['<pad>', '<bos>', '<eos>', '<unk>', *list('abcdef \n')]
        spec = {'kind': 'character-v1', 'tokens': tokens, 'bos_id': 1, 'eos_id': 2, 'unk_id': 3}
        # Everything the owner made lives in project A, so project B sees none of it until it adopts.
        self.tok = TokenizerVersion.objects.create(tenant_id=t, project=self.a, name='character', vocabulary_size=len(tokens),
                                                   compatibility={'character_v1': {'tokens': tokens}})
        raw, weights = pack_safetensors(CausalTextModel(len(tokens), n_embd=4, lora_r=2, lora_alpha=4, seed=123).export_tensors())
        bundle = {'config.json': {'vocab_size': len(tokens), 'n_embd': 4, 'lora_r': 2, 'lora_alpha': 4}, 'weights_manifest.json': weights,
                  'model.safetensors.b64': base64.b64encode(raw).decode(), 'tokenizer_config.json': spec}
        base_artifact = self.artifact(self.a, 'base.json', json.dumps(bundle).encode(), 'application/json')
        model = Model.objects.create(tenant_id=t, project=self.a, name='Tiny base')
        self.base = ModelVersion.objects.create(tenant_id=t, project=self.a, model=model, revision_no=1, tokenizer=self.tok,
                                                architecture_ref=RUNTIME_ID, artifact_manifest_id=str(base_artifact.artifact_id))
        self.data_a = self.dataset(self.a, 'Owner text', ['ab ab ab', 'cd cd cd'])
        self.data_b = self.dataset(self.b, 'Reuser text', ['ef ef ef', 'fe fe fe'])
        manifest = runner_manifest()
        self.runner = RunnerManifest.objects.create(tenant_id=t, name='CPU contract', version='1', manifest=manifest,
                                                    digest=digest(manifest), compatibility={'contract_digest': CONTRACT_DIGEST})
        self.pool = WorkerPool.objects.create(tenant_id=t, name='local-cpu', queue_name='cpu', status='active')
        self.worker = Worker.objects.create(tenant_id=t, name='local', pool=self.pool, slots=1,
                                            capabilities={'training_runtime': CONTRACT_DIGEST, 'memory_bytes': LIMITS['memory_bytes']},
                                            status=Worker.Status.AVAILABLE)
        self.policy = BudgetPolicy.objects.create(tenant_id=t, name='steps', period='lifetime', unit='training_steps', limit_amount=100)

    def artifact(self, project, key, raw, media):
        artifact = Artifact.objects.create(tenant_id=self.tenant.pk, project=project, storage_location_id='local', object_key=key,
                                           sha256=hashlib.sha256(raw).hexdigest(), byte_size=len(raw), media_type=media)
        upload_staged_artifact(artifact, io.BytesIO(raw), backend=artifact_storage_backend())
        return artifact

    def dataset(self, project, name, texts):
        rows = [{'schema_version': '1.0', 'sample_id': str(uuid.uuid4()), 'source_group_id': str(i),
                 'blocks': [{'block_id': 'text', 'type': 'text', 'text': text}],
                 'provenance': {'source_snapshot_ref': 'reference', 'source_record_key': str(i),
                                'content_sha256': hashlib.sha256(text.encode()).hexdigest()}} for i, text in enumerate(texts)]
        source = self.artifact(project, f'{name}.jsonl', b''.join(json.dumps(r).encode() + b'\n' for r in rows), 'application/x-ndjson')
        dataset = Dataset.objects.create(tenant_id=self.tenant.pk, project=project, name=name)
        return publish_prepared_dataset(dataset, source, validation_percent=0, test_percent=0)

    def headers(self, project):
        return {'HTTP_X_PROJECT_ID': str(project.pk)}

    def launch(self, project, base, dataset, key):
        payload = {'recipe_type': 'full_sft', 'tokenizer_version': self.tok.pk, 'base_model_version': base.pk,
                   'dataset_revision': dataset.pk, 'runner_manifest': self.runner.pk, 'pool': self.pool.pk,
                   'budget_policy_id': str(self.policy.policy_id), 'total_steps': 3}
        return self.client.post('/api/v1/training-runs/', payload, format='json', HTTP_IDEMPOTENCY_KEY=key, **self.headers(project))

    def train(self, project, base, dataset, key):
        response = self.launch(project, base, dataset, key)
        self.assertEqual(response.status_code, 201, response.data)
        run = TrainingRun.all_objects.get(run_id=response.data['run_id'])
        descriptor = claim_job(self.worker)
        outcome = execute_claim(self.worker, descriptor, training_worker_executor)
        self.assertEqual(outcome['status'], JobAttempt.Status.SUCCEEDED, JobAttempt.all_objects.last().error)
        run.refresh_from_db()
        self.assertEqual(run.status, 'completed')
        return run


class TrainOnASharedModelTests(SharedModelSetup):
    def answer(self, version, project):
        from modelanvil.runners.inference import generate, local_session
        version = ModelVersion.all_objects.get(pk=version.pk)
        with local_session(version, tenant=self.tenant.pk, project=project.pk) as session:
            return list(generate(session, [{'role': 'user', 'content': 'ab'}], max_tokens=4))

    def test_a_project_trains_on_a_model_it_adopted_and_loses_it_when_it_stops(self):
        first = self.train(self.a, self.base, self.data_a, 'owner')
        shared = first.output_model_version
        self.assertEqual(shared.project_id, self.a.pk)

        # Not adopted yet: project B cannot pick the model as a base.
        self.assertGreaterEqual(self.launch(self.b, shared, self.data_b, 'early').status_code, 400)

        listing = self.client.post('/api/v1/exchange/listings/', {'training_run': str(first.run_id)}, format='json', **self.headers(self.a))
        self.assertEqual(listing.status_code, 201, listing.content)
        adopted = self.client.post(f"/api/v1/exchange/listings/{listing.json()['id']}/adopt/", {}, format='json', **self.headers(self.b))
        self.assertEqual(adopted.status_code, 200, adopted.content)
        granted = set(ProjectGrant.objects.filter(granted_to_project=self.b).values_list('resource_type', flat=True))
        self.assertEqual(granted, {'modelversion', 'model', 'tokenizerversion', 'trainingrun', 'artifact'})
        self.assertTrue(set(ProjectGrant.objects.filter(granted_to_project=self.b).values_list('role', flat=True)) == {Role.VIEWER})

        # B can chat with the adopted model: its committed files load from B's side.
        parts = self.answer(shared, self.b)
        self.assertEqual(parts[-1]['usage']['completion_tokens'], 4)
        self.assertTrue(''.join(part.get('text', '') for part in parts))

        second = self.train(self.b, shared, self.data_b, 'reuser')
        self.assertEqual(second.project_id, self.b.pk)
        self.assertEqual(second.base_model_version_id, shared.pk)
        self.assertEqual(second.output_model_version.project_id, self.b.pk)
        # The passport of the new model traces it back through the shared one to the original base.
        passport = self.client.get(f'/api/v1/training-runs/{second.run_id}/passport/', **self.headers(self.b)).json()
        self.assertEqual(len(passport['lineage']), 3)
        self.assertEqual(passport['lineage'][1]['model_id'], str(shared.model_version_id))

        # B cannot pass A's files on: sharing the new model from B is refused while it is built on them.
        reshare = self.client.post('/api/v1/exchange/listings/', {'training_run': str(second.run_id)}, format='json', **self.headers(self.b))
        self.assertEqual(reshare.status_code, 409, reshare.content)
        self.assertIn('another project', reshare.content.decode())

        # Project B never gained write access to anything of project A's.
        self.assertEqual(self.client.patch(f'/api/v1/datasets/{self.data_a.dataset_id}/', {'name': 'x'}, format='json',
                                           **self.headers(self.b)).status_code // 100, 4)

        released = self.client.post(f"/api/v1/exchange/listings/{listing.json()['id']}/release/", {}, format='json', **self.headers(self.b))
        self.assertEqual(released.status_code, 200, released.content)
        self.assertFalse(ProjectGrant.objects.filter(granted_to_project=self.b).exists())
        with self.assertRaisesRegex(ValueError, 'unavailable in this project'):
            self.answer(shared, self.b)
        self.assertGreaterEqual(self.launch(self.b, shared, self.data_b, 'after').status_code, 400)
