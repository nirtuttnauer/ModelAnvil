"""Train on a second computer at home, end to end, and compare with training on this one.

Starts helper mode as its own process (with its own data folder, as a second computer would
have), starts a fresh main installation in <work dir>, pairs the two with the pairing code,
imports a Hugging Face model, launches the same LoRA run twice through the API (once on this
computer's worker, once on the paired helper) and writes <work dir>/results.json with both
runs' losses, wall-clock times, bytes sent and whether the trained weights are identical.

Usage (in a venv with requirements.txt and requirements.gpu.txt):
    python scripts/home_training_check.py <hugging face model dir | tiny> <new work dir> [steps]
    python scripts/home_training_check.py <model dir> <new work dir> [steps] --helper <address>:<port> --code <code>

With --helper, no local helper is started: the run goes to helper mode on another computer
(start it there with MODELANVIL_EXPERIMENTAL_HOME_TRAINING=1 python manage.py run_home_helper).
"""
import argparse
import hashlib
import io
import json
import os
import random
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('model')
parser.add_argument('work')
parser.add_argument('steps', nargs='?', type=int, default=40)
parser.add_argument('--helper', help='address:port of helper mode on another computer')
parser.add_argument('--code', help='pairing code shown by that helper')
parser.add_argument('--skip-local', action='store_true', help='only train on the helper')
args = parser.parse_args()
WORK = Path(args.work).resolve()
if WORK.exists() and any(WORK.iterdir()):
    raise SystemExit('Use a new, empty work directory.')
WORK.mkdir(parents=True, exist_ok=True)
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
FLAGS = {'MODELANVIL_EXPERIMENTAL_SCALE_TRAINING': '1', 'MODELANVIL_EXPERIMENTAL_HOME_TRAINING': '1', 'HF_HUB_OFFLINE': '1'}


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


helper_process = None
if args.helper:
    helper_address, helper_port = args.helper.rsplit(':', 1)
    code = args.code
else:
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        helper_port = probe.getsockname()[1]
    helper_address = '127.0.0.1'
    helper_home = WORK / 'helper'
    helper_home.mkdir()
    env = {**os.environ, **FLAGS, 'MODELANVIL_HOME': str(helper_home), 'DJANGO_SETTINGS_MODULE': 'modelanvil.settings'}
    log(f'Starting helper mode in its own process on port {helper_port}')
    helper_log = open(WORK / 'helper.log', 'w')
    helper_process = subprocess.Popen([sys.executable, str(REPO / 'manage.py'), 'run_home_helper', '--host', '127.0.0.1', '--port',
                                       str(helper_port), '--no-discovery', '--name', 'Helper (second process)'],
                                      env=env, stdout=helper_log, stderr=subprocess.STDOUT, cwd=str(REPO))
    for _ in range(300):
        state_file = helper_home / 'home-helper' / 'state.json'
        if state_file.exists():
            state = json.loads(state_file.read_text())
            if state.get('running') and state.get('port') == int(helper_port):
                code = state['code']
                break
        if helper_process.poll() is not None:
            raise SystemExit('Helper mode exited. See ' + str(WORK / 'helper.log'))
        time.sleep(0.2)
    else:
        raise SystemExit('Helper mode did not start.')

(WORK / 'main').mkdir()
os.environ.update(FLAGS, MODELANVIL_HOME=str(WORK / 'main'), DJANGO_SETTINGS_MODULE='modelanvil.settings')
import django  # noqa: E402
django.setup()
from django.conf import settings  # noqa: E402
from django.core.management import call_command  # noqa: E402

settings.ALLOWED_HOSTS = [*settings.ALLOWED_HOSTS, 'testserver']
call_command('migrate', verbosity=0)

from rest_framework.test import APIClient  # noqa: E402
from modelanvil.artifacts.models import Artifact, Dataset  # noqa: E402
from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact  # noqa: E402
from modelanvil.budgets.models import BudgetPolicy  # noqa: E402
from modelanvil.compute import home_service  # noqa: E402
from modelanvil.compute.models import HomeComputer  # noqa: E402
from modelanvil.core.tenancy import set_active_project, set_active_tenant  # noqa: E402
from modelanvil.data.publication import publish_prepared_dataset  # noqa: E402
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key  # noqa: E402
from modelanvil.jobs.executor import execute_one  # noqa: E402
from modelanvil.jobs.models import Worker, WorkerPool  # noqa: E402
from modelanvil.jobs.setup import scale_device  # noqa: E402
from modelanvil.runners.model_catalog import filename_allowed, publish_files  # noqa: E402
from modelanvil.runners.models import RunnerManifest, TrainingRun  # noqa: E402
from modelanvil.runners.training import scale_runtime  # noqa: E402
from modelanvil.runners.training.executor import training_worker_executor  # noqa: E402

if args.model == 'tiny':
    from modelanvil.runners.training.test_scale_runtime import tiny_model
    MODEL = tiny_model(WORK / 'tiny-llama', vocab_texts=[f'What is {a} plus {b}? {a} plus {b} is {a + b}.' for a in range(2, 40) for b in range(2, 12)])
else:
    MODEL = Path(args.model).resolve()

tenant = Tenant.objects.create(slug='home-check', name='Home training check')
set_active_tenant(tenant.pk)
team = Team.objects.create(tenant_id=tenant.pk, name='Team', slug='team')
project = Project.objects.create(tenant_id=tenant.pk, team=team, name='Home training check', slug='check')
set_active_project(project.pk)
secret, hashed = generate_api_key()
ApiKey.objects.create(tenant=tenant, name='admin', role=Role.ADMIN, secret_hash=hashed)
client = APIClient()
client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(project.pk))
org = APIClient()
org.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')


def store(raw, media='application/octet-stream', reference=True):
    artifact = Artifact.objects.create(tenant_id=tenant.pk, project_id=project.pk, storage_location_id='local', object_key=f'check/{uuid.uuid4()}',
                                       sha256=hashlib.sha256(raw).hexdigest(), byte_size=len(raw), media_type=media)
    upload_staged_artifact(artifact, io.BytesIO(raw), backend=artifact_storage_backend())
    return {'artifact_id': str(artifact.artifact_id), 'sha256': artifact.sha256, 'byte_size': artifact.byte_size} if reference else artifact


log(f'Importing {MODEL.name}')
files = {p.name: store(p.read_bytes()) for p in MODEL.iterdir() if p.is_file() and filename_allowed(p.name)}
base = publish_files(files, tenant=tenant.pk, project=project.pk, name=MODEL.name, source={'repo_id': f'local/{MODEL.name}', 'revision': 'local'},
                     format='safetensors', license_expression='apache-2.0')
rng = random.Random(7)
rows = []
for i in range(400):
    a, b = rng.randint(2, 39), rng.randint(2, 11)
    question, answer = f'What is {a} plus {b}?', f'{a} plus {b} is {a + b}.'
    rows.append({'schema_version': '1.0', 'sample_id': str(uuid.uuid4()), 'source_group_id': str(i),
                 'blocks': [{'block_id': 'u', 'type': 'text', 'role': 'user', 'text': question},
                            {'block_id': 'a', 'type': 'text', 'role': 'assistant', 'text': answer}],
                 'provenance': {'source_snapshot_ref': 'check', 'source_record_key': str(i),
                                'content_sha256': hashlib.sha256((question + answer).encode()).hexdigest()}})
source = store(b''.join(json.dumps(r).encode() + b'\n' for r in rows), 'application/x-ndjson', reference=False)
dataset = publish_prepared_dataset(Dataset.objects.create(tenant_id=tenant.pk, project_id=project.pk, name='addition'), source,
                                   validation_percent=10, test_percent=5)
manifest = scale_runtime.runner_manifest()
runner = RunnerManifest.objects.create(tenant_id=tenant.pk, name='any model', version='1', manifest=manifest,
                                       digest=scale_runtime.digest(manifest), compatibility={'contract_digest': scale_runtime.CONTRACT_DIGEST})
policy = BudgetPolicy.objects.create(tenant_id=tenant.pk, name='steps', period='lifetime', unit='training_steps', limit_amount=100000)

log(f'Pairing with {helper_address}:{helper_port} using code {code}')
paired = org.post('/api/v1/home-computers/pair/', {'address': helper_address, 'port': int(helper_port), 'code': code}, format='json')
if paired.status_code != 201:
    raise SystemExit(f'Pairing refused: {paired.content.decode()[:2000]}')
computer = HomeComputer.objects.get(computer_id=paired.json()['id'])
log(f"Paired: {paired.json()['name']} ({paired.json()['backend']} {paired.json()['device']}), state {paired.json()['state']}")
if paired.json()['state'] != 'ready':
    raise SystemExit('Helper is not ready: ' + paired.json()['message'])
stop = threading.Event()
threading.Thread(target=home_service.serve, args=(stop, 2.0), daemon=True).start()

training = {'micro_batch_size': 4, 'gradient_accumulation_steps': 2, 'sequence_length': 128, 'packing': True,
            'checkpoint_every': max(1, args.steps // 2), 'learning_rate': 2e-4,
            'lora': {'r': 16, 'alpha': 32, 'dropout': 0.0, 'target_modules': 'all-linear'}}


def launch(pool, label):
    payload = {'recipe_type': 'lora_adapter', 'tokenizer_version': base.tokenizer_id, 'base_model_version': base.pk,
               'dataset_revision': dataset.pk, 'runner_manifest': runner.pk, 'pool': pool.pk, 'budget_policy_id': str(policy.policy_id),
               'total_steps': args.steps, 'execution_mode': 'worker', 'initialization_seed': 42, 'hyperparameters': {'training': training}}
    preflight = client.post('/api/v1/training-runs/preflight/', payload, format='json')
    if preflight.status_code != 200 or preflight.data.get('status') != 'approved':
        raise SystemExit(f'{label} preflight refused: {json.dumps(preflight.data, default=str)[:3000]}')
    response = client.post('/api/v1/training-runs/', {**payload, 'preflight_token': preflight.data['preflight_token']},
                           format='json', HTTP_IDEMPOTENCY_KEY=str(uuid.uuid4()))
    if response.status_code != 201:
        raise SystemExit(f'{label} launch refused: {json.dumps(response.data, default=str)[:3000]}')
    return TrainingRun.all_objects.get(run_id=response.data['run_id'])


def wait(run, label):
    started, seen = time.time(), 0
    while True:
        run.refresh_from_db()
        for metric in (run.metrics_log or [])[seen:]:
            log(f"{label}: step {metric.get('step')} loss {metric.get('loss')}")
        seen = len(run.metrics_log or [])
        if run.status in ('completed', 'failed', 'cancelled'):
            return round(time.time() - started, 1)
        time.sleep(0.5)


def summary(run, seconds):
    version = run.output_model_version
    return {'run_id': str(run.run_id), 'status': run.status, 'wall_seconds': seconds,
            'losses': [round(m['loss'], 6) for m in run.metrics_log or []],
            'validation': [{'step': c.step, 'validation_loss': c.metrics.get('validation_loss')} for c in run.checkpoints.order_by('step')],
            'device': run.hardware_config['pins']['accelerator']['device'].get('id'),
            'weights_sha256': version.metadata.get('weights_sha256') if version else None,
            'transfer': run.hardware_config.get('home_computer')}


results = {'model': MODEL.name, 'steps': args.steps, 'training': training, 'helper': paired.json()}
if not args.skip_local:
    selector, count = scale_device()
    observed = scale_runtime.observed_device(selector, count)
    import importlib.metadata
    local_pool = WorkerPool.objects.create(tenant_id=tenant.pk, name='This computer', status='active')
    local = Worker.objects.create(tenant_id=tenant.pk, name='This computer', pool=local_pool, slots=1, status=Worker.Status.AVAILABLE,
        capabilities={'training_runtime': scale_runtime.CONTRACT_DIGEST, 'memory_bytes': max(16 * 1024**3, observed['capacity_bytes']),
                      'gpu_backend': observed['device']['backend'], 'gpu_device': observed['device']['id'], 'gpu_count': count,
                      'gpu_packages': {n: importlib.metadata.version(n).split('+')[0] for n in scale_runtime.PACKAGES}})
    run = launch(local_pool, 'This computer')
    log('Training on this computer')
    threading.Thread(target=execute_one, args=(local, training_worker_executor), daemon=True).start()
    results['this_computer'] = summary(run, wait(run, 'This computer'))
run = launch(computer.worker.pool, 'Helper')
log(f'Training on {computer.name}')
results['helper_run'] = summary(run, wait(run, 'Helper'))
stop.set()
if 'this_computer' in results:
    results['identical_weights'] = results['this_computer']['weights_sha256'] == results['helper_run']['weights_sha256']
    results['identical_losses'] = results['this_computer']['losses'] == results['helper_run']['losses']
if helper_process:
    helper_process.terminate()
    helper_process.wait(30)
(WORK / 'results.json').write_text(json.dumps(results, indent=2, default=str))
print(json.dumps({k: v for k, v in results.items() if k != 'training'}, indent=2, default=str))
ok = results['helper_run']['status'] == 'completed' and results.get('identical_weights', True)
raise SystemExit(0 if ok else 1)
