"""Register one local worker for the experimental any-model runtime.

The any-model runtime trains an imported decoder on this machine's GPU. This is
the local-worker counterpart of ``setup_gpu_training`` for that runtime: it
creates the runner manifest, worker pool, worker and step budget, validates the
whole launch with the runtime's own resolver, and prints the payload the
Fine-tune page submits.

    MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=1 manage.py setup_scale_training \\
        --tenant-id <uuid> --project-id <uuid> --name hammerhead \\
        --model-version 1 --dataset-revision 1 --device mps:0 --steps 3
"""
from __future__ import annotations

import json
import uuid

from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from modelanvil.artifacts.models import DatasetRevision
from modelanvil.budgets.models import BudgetPolicy
from modelanvil.identity.models import Project
from modelanvil.jobs.models import Worker, WorkerPool
from modelanvil.runners.models import ModelVersion, RunnerManifest
from modelanvil.runners.training import scale_runtime
from modelanvil.runners.training.hardware import total_memory_bytes


class Command(BaseCommand):
    help = 'Register one local worker for the experimental any-model runtime and print its launch payload.'

    def add_arguments(self, parser):
        parser.add_argument('--tenant-id', type=uuid.UUID, required=True)
        parser.add_argument('--project-id', type=uuid.UUID, required=True)
        parser.add_argument('--name', required=True)
        parser.add_argument('--model-version', type=int, required=True)
        parser.add_argument('--dataset-revision', type=int, required=True)
        parser.add_argument('--device', default='mps:0')
        parser.add_argument('--recipe', default='full_sft', choices=sorted(scale_runtime.RECIPES))
        parser.add_argument('--steps', type=int, default=3)

    @transaction.atomic
    def handle(self, *args, **options):
        tenant, project, name = options['tenant_id'], options['project_id'], options['name'].strip()
        if not name or len(name) > 80:
            raise CommandError('Use a unique 1-80 character name.')
        if not Project.all_objects.filter(pk=project, tenant_id=tenant).exists():
            raise CommandError('Select a project belonging to the tenant.')
        if not 1 <= options['steps'] <= scale_runtime.LIMITS['steps']:
            raise CommandError(f'Use 1-{scale_runtime.LIMITS["steps"]} steps.')
        version = ModelVersion.all_objects.filter(pk=options['model_version'], tenant_id=tenant, project_id=project).first()
        if version is None:
            raise CommandError('Model version not found in that project.')
        revision = DatasetRevision.all_objects.filter(pk=options['dataset_revision'], tenant_id=tenant).first()
        if revision is None:
            raise CommandError('Dataset revision not found.')
        if version.architecture_ref != scale_runtime.ARCHITECTURE:
            raise CommandError(f'This worker trains {scale_runtime.ARCHITECTURE} snapshots; '
                               f'the model version is {version.architecture_ref}.')
        scale_runtime.require_enabled()
        scale_runtime.require_packages()
        observed = scale_runtime.observed_device(options['device'])
        memory = total_memory_bytes()
        if memory is None or memory < scale_runtime.LIMITS['memory_bytes']:
            raise CommandError('Host memory is unknown or below the runtime minimum.')
        if Worker.all_objects.filter(tenant_id=tenant, name=f'{name}-gpu').exists():
            raise CommandError('Worker name already exists; use a new name.')
        manifest = scale_runtime.runner_manifest()
        runner = RunnerManifest.all_objects.create(tenant_id=tenant, name=f'{name}-runner', version='1',
            manifest=manifest, digest=scale_runtime.digest(manifest),
            compatibility={'contract_digest': scale_runtime.CONTRACT_DIGEST})
        pool = WorkerPool.all_objects.create(tenant_id=tenant, name=f'{name}-gpu', status='active')
        worker = Worker.all_objects.create(tenant_id=tenant, pool=pool, name=f'{name}-gpu', slots=1,
            capabilities={'training_runtime': scale_runtime.CONTRACT_DIGEST, 'memory_bytes': memory,
                          'gpu_backend': observed['device']['backend'], 'gpu_device': observed['device']['id'],
                          'gpu_packages': scale_runtime.PACKAGES, 'gpu_count': observed['count']})
        policy = BudgetPolicy.all_objects.create(tenant_id=tenant, name=f'{name}-steps', period='lifetime',
            unit='training_steps', limit_amount=options['steps'])
        training = {'sequence_length': 256, 'micro_batch_size': 1, 'gradient_accumulation_steps': 1,
                    'gradient_checkpointing': True, 'checkpoint_every': options['steps']}
        scale_runtime.resolve_inputs(dataset=revision, base=version, tokenizer=version.tokenizer,
            runner=runner, pool=pool, tenant=tenant, project=project, steps=options['steps'],
            recipe_type=options['recipe'], hyperparameters={'training': training})
        payload = {
            'worker_id': worker.pk,
            'accelerator': observed,
            'launch': {
                'project': str(project), 'execution_mode': 'worker', 'recipe_type': options['recipe'],
                'base_model_version': version.pk, 'tokenizer_version': version.tokenizer_id,
                'dataset_revision': revision.pk, 'runner_manifest': runner.pk, 'pool': pool.pk,
                'budget_policy_id': str(policy.policy_id), 'total_steps': options['steps'],
                'hyperparameters': {'training': training},
            },
        }
        self.stdout.write(json.dumps(payload, indent=2))
