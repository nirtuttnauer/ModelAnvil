"""Trusted local service prepares pinned resources; browser requests cannot select code or paths."""
import hashlib
import io
import json
from pathlib import Path
import threading
import uuid

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from modelanvil.artifacts.models import Artifact, DeletionTombstone
from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
from modelanvil.budgets.models import BudgetPolicy
from modelanvil.core.privacy import starter_model_allowed
from modelanvil.identity.models import Project
from modelanvil.jobs.models import Worker, WorkerPool
from modelanvil.runners.models import LocalTrainingHost, Model, ModelVersion, RunnerManifest, TokenizerVersion
from modelanvil.runners.training import hf_runtime


OFFLINE_MESSAGE = 'Local training is offline. The installation owner needs to start the managed training service: python manage.py run_local'


def _desktop_offline_message(host):
    """The desktop app runs the training service itself; say what it is waiting for instead."""
    from modelanvil import desktop_runtime
    runtime = desktop_runtime.status()
    if not runtime['supported'] and runtime['state'] != 'installed':
        return runtime['detail'], runtime
    if runtime['state'] == 'installing':
        return 'Installing the training runtime. Training on this computer starts when it finishes.', runtime
    if runtime['state'] != 'installed':
        return 'Install the training runtime to fine-tune on this computer.', runtime
    if host and host.status == 'error' and host.error:
        return host.error, runtime  # The service stopped; it retries on its own.
    return 'Local training is starting. This can take a minute the first time.', runtime


# The size of the pinned weights, so a person knows it before saying yes. The other files are small.
STARTER_BYTES = {hf_runtime.GUIDED_SOURCE['repo_id']: 269_060_552, hf_runtime.LARGE_GUIDED_SOURCE['repo_id']: 3_422_777_952}
STARTER_MESSAGES = {
    'needed': 'Training needs a starter model that is not on this computer yet. The owner of this installation can allow the download on the Get started page.',
    'downloading': 'Downloading the starter model. Training on this computer starts when it finishes.',
    'offline': 'Training needs a starter model that is not on this computer, and this installation is offline (MODELANVIL_OFFLINE=1).',
    'blocked': 'Training needs a starter model that is not on this computer, and MODELANVIL_PUBLIC_MODEL_DOWNLOADS=0 stops its download.',
}


def _fresh(host):
    return bool(host and host.last_heartbeat_at and 0 <= (timezone.now() - host.last_heartbeat_at).total_seconds() <= 15)


def starter_model(host):
    """What the running service waits for when the starter model is missing, else None."""
    if not _fresh(host) or host.status not in ('needs_model', 'downloading'):
        return None
    if settings.MODELANVIL_OFFLINE:
        state = 'offline'
    elif host.status == 'downloading' or starter_model_allowed():
        state = 'downloading'
    else:
        state = 'needed' if settings.MODELANVIL_ASK_MODEL_DOWNLOADS else 'blocked'
    source = recommended_source()
    return {'state': state, 'repo_id': source['repo_id'], 'bytes': STARTER_BYTES[source['repo_id']]}


def host_status():
    host = LocalTrainingHost.objects.filter(name='local').first()
    fresh, starter = _fresh(host), starter_model(host)
    available = bool(fresh and host.status in ('ready', 'training') and host.build_digest == hf_runtime.build_digest())
    offline, runtime = _desktop_offline_message(host) if settings.MODELANVIL_DESKTOP else (OFFLINE_MESSAGE, None)
    status = {'available': available, 'busy': bool(available and host.status == 'training'),
            'device': host.device if available else None,
            'memory_bytes': host.memory_bytes if available and host.memory_bytes > 0 else None,
            'memory_observed_at': host.last_heartbeat_at if available else None,
            'memory_basis': 'Observed total system memory; currently free memory is not reported.',
            'message': 'Your computer is training another model. You can prepare your dataset while it finishes.' if available and host.status == 'training'
                       else 'Training runs on this computer. No server commands or cloud account needed.' if available
                       else STARTER_MESSAGES[starter['state']] if starter
                       else host.error if fresh and host.error else offline}
    if starter:
        status['starter_model'] = starter
    if runtime is not None:
        status['desktop_runtime'] = runtime
    return status


def refresh_evaluation_capabilities(worker, host):
    """The same managed worker scores guided candidates; browsers cannot choose its runtime."""
    from modelanvil.runners.eval_worker import BUILD_DIGEST, CONTRACT_DIGEST
    capabilities = {**worker.capabilities, 'evaluation_runtime': CONTRACT_DIGEST, 'evaluation_build': BUILD_DIGEST,
                    'memory_bytes': host.memory_bytes}
    if capabilities != worker.capabilities:
        Worker.all_objects.filter(pk=worker.pk, tenant_id=worker.tenant_id).update(capabilities=capabilities)
        worker.capabilities = capabilities


def recommended_source():
    host = LocalTrainingHost.objects.filter(name='local').first()
    return hf_runtime.LARGE_GUIDED_SOURCE if host and host.device.startswith('mps:') and host.memory_bytes >= 32 * 1024**3 else hf_runtime.GUIDED_SOURCE


def guided_limit():
    """The longest example, in tokens, that guided training takes on this computer. Training itself checks with the same rule."""
    host = LocalTrainingHost.objects.filter(name='local').first()
    return hf_runtime.sequence_limit(recommended_source(), backend=host.device.split(':')[0] if host else '', memory_bytes=host.memory_bytes if host else 0)


def model_directory(source):
    name, folder = source['repo_id'].split('/')[-1].lower(), settings.MODELANVIL_FILES_FOLDER
    return Path(settings.MODELANVIL_LOCAL_MODEL_DIR or (folder / 'starter-models' / name if folder else settings.MODELANVIL_HOME / 'data' / name))


def managed_name(source, project):
    return f'Managed {source["repo_id"].split("/")[-1]} · {project}'


def guided_tokenizer():
    """The tokenizer of the model this computer fine-tunes, or None while its files or the runtime are not here. Never downloads."""
    source = recommended_source()
    directory = model_directory(source)
    names = [name for name in hf_runtime.GUIDED_FILE_HASHES if name not in ('model.safetensors', 'config.json')]
    try:
        for name in names:
            path = directory / name
            if path.stat().st_size > hf_runtime.LIMITS['aux_bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != hf_runtime.GUIDED_FILE_HASHES[name]:
                return None
        return hf_runtime._tokenizer(directory)
    except (OSError, ImportError, ValueError):
        return None


def starter_model_missing():
    source = recommended_source()
    hashes = hf_runtime.LARGE_GUIDED_FILE_HASHES if source == hf_runtime.LARGE_GUIDED_SOURCE else hf_runtime.GUIDED_FILE_HASHES
    return any(not (model_directory(source) / name).exists() for name in hashes)


def verified_model_directory(*, download=False):
    source = recommended_source()
    directory = model_directory(source)
    hashes = hf_runtime.LARGE_GUIDED_FILE_HASHES if source == hf_runtime.LARGE_GUIDED_SOURCE else hf_runtime.GUIDED_FILE_HASHES
    for name, expected in hashes.items():
        path = directory / name
        if not path.exists() and download:
            from modelanvil.core.privacy import acquisition_scope, require_destination, install_hub_guard
            from huggingface_hub import hf_hub_download
            with acquisition_scope(None, None, public_provisioning=True):
                require_destination('https://huggingface.co')
                install_hub_guard()
                hf_hub_download(source['repo_id'], name, revision=source['revision'],
                                local_dir=directory, token=False)
        try:
            maximum = hf_runtime.LIMITS['weight_bytes'] if name.endswith('.safetensors') else hf_runtime.LIMITS['aux_bytes']
            if not 1 <= path.stat().st_size <= maximum:
                raise ValueError('The bundled model exceeds its verified file limits.')
            sha = hashlib.sha256()
            with path.open('rb') as stream:
                while block := stream.read(1024 * 1024):
                    sha.update(block)
            if sha.hexdigest() != expected:
                raise ValueError('The bundled model checksum changed. Restore the pinned SmolLM2 snapshot.')
        except OSError:
            raise ValueError('The pretrained model is unavailable. The managed service will prepare it before training.') from None
    return directory


def _store(tenant, project, name, payload=None, path=None):
    sha = hashlib.sha256()
    if path is not None:
        with path.open('rb') as stream:
            while block := stream.read(1024 * 1024):
                sha.update(block)
        size = path.stat().st_size
    else:
        sha.update(payload)
        size = len(payload)
    artifact = Artifact.all_objects.create(tenant_id=tenant, project_id=project, storage_location_id='local',
        object_key=f'managed-models/{uuid.uuid4()}/{name}', sha256=sha.hexdigest(), byte_size=size,
        media_type='application/octet-stream' if path else 'application/json')
    if path is not None:
        with path.open('rb') as stream:
            upload_staged_artifact(artifact, stream, backend=artifact_storage_backend())
    else:
        upload_staged_artifact(artifact, io.BytesIO(payload), backend=artifact_storage_backend())
    return artifact


_copying = threading.Lock()


def _stored_model_files(tenant, project, directory, hashes):
    """Copy the base model's files (3.4 GB for the 1.7B one) into the artifact store, reusing earlier copies.

    This runs before the registration transaction. SQLite has one writer, so copying inside it kept the
    training service's heartbeat out until that gave up with "database is locked" and stopped.
    """
    files = {}
    deleted = DeletionTombstone.all_objects.filter(tenant_id=tenant, resource_type='artifact').values_list('resource_id', flat=True)
    with _copying:  # a second tab waits here, then finds the files already stored
        for name, sha in hashes.items():
            stored = Artifact.all_objects.filter(tenant_id=tenant, project_id=project, sha256=sha, state=Artifact.State.COMMITTED,
                object_key__startswith='managed-models/', object_key__endswith=f'/{name}').order_by('pk')
            stored = next((a for a in stored if str(a.artifact_id) not in set(deleted)), None)
            files[name] = hf_runtime.file_ref(stored or _store(tenant, project, name, path=directory / name))
    return files


ALLOWANCE = 'Guided training allowance'


def training_allowance(tenant, *, allow_new):
    """The workspace's allowance for guided training. Only its owner or an administrator (``allow_new``) may set up the first one."""
    if allow_new:
        policy, _ = BudgetPolicy.all_objects.get_or_create(tenant_id=tenant, name=ALLOWANCE,
            defaults={'unit': 'training_steps', 'period': 'lifetime', 'limit_amount': 10000})
    else:
        policy = BudgetPolicy.all_objects.filter(tenant_id=tenant, name=ALLOWANCE).first()
        if policy is None:
            raise ValueError('The workspace owner needs to enable its guided training allowance before you can train.')
    if not policy.enabled or policy.unit != 'training_steps':
        raise ValueError('Managed compute or its training allowance has been paused by the workspace owner.')
    return policy


def prepare_resources(tenant, project, *, allow_new_allowance=True):
    if not host_status()['available']:
        raise ValueError(host_status()['message'])
    if not allow_new_allowance:
        training_allowance(tenant, allow_new=False)
    hf_runtime.require_packages()
    source = recommended_source()
    large = source == hf_runtime.LARGE_GUIDED_SOURCE
    if large:
        hf_runtime.require_adapter_package()
    directory = verified_model_directory()
    host = LocalTrainingHost.objects.get(name='local')
    observed = hf_runtime.observed_device(host.device)
    if not hasattr(artifact_storage_backend(), 'root'):
        raise ValueError('Managed local training requires local artifact storage.')
    name = managed_name(source, project)
    files = None
    if not Project.all_objects.filter(pk=project, tenant_id=tenant).exists():
        raise Project.DoesNotExist('Project not found.')
    if not ModelVersion.all_objects.filter(tenant_id=tenant, project_id=project, model__name=name, revision_no=1).exists():
        files = _stored_model_files(tenant, project, directory,
                                    hf_runtime.LARGE_GUIDED_FILE_HASHES if large else hf_runtime.GUIDED_FILE_HASHES)
    # Project locking prevents duplicate model registration on retry or a second tab.
    with transaction.atomic():
        Project.all_objects.select_for_update().get(pk=project, tenant_id=tenant)
        model, _ = Model.all_objects.get_or_create(tenant_id=tenant, project_id=project, name=name,
            defaults={'description': 'Instruction-tuned SmolLM2 for guided local fine-tuning.', 'intended_tasks': ['text_generation']})
        base = ModelVersion.all_objects.filter(tenant_id=tenant, project_id=project, model=model, revision_no=1).first()
        if base is None:
            if files is None:
                raise ValueError('The managed base model was removed while it was being prepared. Try again.')
            manifest = _store(tenant, project, 'snapshot.json', payload=json.dumps({'source': source, 'files': files}, sort_keys=True).encode())
            spec = hf_runtime._tokenizer(directory)
            tokenizer = TokenizerVersion.all_objects.create(tenant_id=tenant, project_id=project,
                name=f'{source["repo_id"].split("/")[-1]} matching tokenizer', vocabulary_size=len(spec), compatibility={'hf_snapshot': source},
                chat_template=getattr(spec, 'chat_template', '') or '',
                special_tokens={k: v for k, v in spec.special_tokens_map.items() if isinstance(v, str)})
            base = ModelVersion.all_objects.create(tenant_id=tenant, project_id=project, model=model, revision_no=1,
                tokenizer=tokenizer, architecture_ref=hf_runtime.RUNTIME_ID, artifact_manifest_id=str(manifest.artifact_id),
                license_evidence='Apache-2.0', metadata={'snapshot_manifest': hf_runtime.file_ref(manifest),
                    'vocab_size': len(spec), 'source': source, 'managed_local': True})
        if base.architecture_ref != hf_runtime.RUNTIME_ID or base.metadata.get('source') != source:
            raise ValueError('The managed base model registration changed. Restore its verified source.')
        value = hf_runtime.runner_manifest()
        runner, _ = RunnerManifest.all_objects.get_or_create(tenant_id=tenant, digest=hf_runtime.digest(value),
            defaults={'name': 'Managed local fine-tuning', 'version': hf_runtime.CONTRACT_DIGEST[:12], 'manifest': value,
                      'compatibility': {'contract_digest': hf_runtime.CONTRACT_DIGEST}})
        pool, _ = WorkerPool.all_objects.get_or_create(tenant_id=tenant, name=f'Managed local fine-tuning · {hf_runtime.CONTRACT_DIGEST[:8]}')
        worker, created = Worker.all_objects.get_or_create(tenant_id=tenant, name=pool.name, pool=pool,
            defaults={'slots': 1, 'last_heartbeat_at': timezone.now(), 'capabilities': {
                'managed_local': True, 'training_runtime': hf_runtime.CONTRACT_DIGEST, 'memory_bytes': host.memory_bytes,
                'gpu_backend': observed['device']['backend'], 'gpu_device': observed['device']['id'], 'gpu_packages': hf_runtime.PACKAGES}})
        if not worker.capabilities.get('managed_local') or worker.capabilities.get('training_runtime') != hf_runtime.CONTRACT_DIGEST:
            raise ValueError('The managed worker registration changed. Restart local training to repair its runtime.')
        refresh_evaluation_capabilities(worker, host)
        policy = training_allowance(tenant, allow_new=True)
        if pool.status != 'active' or not runner.enabled:
            raise ValueError('Managed compute or its training allowance has been paused by the workspace owner.')
        return {'project': str(project), 'execution_mode': 'worker', 'recipe_type': 'lora_adapter' if large else 'full_sft',
                'base_model_version': base.pk, 'tokenizer_version': base.tokenizer_id,
                'runner_manifest': runner.pk, 'pool': pool.pk, 'budget_policy_id': str(policy.policy_id),
                'initialization_seed': 42}
