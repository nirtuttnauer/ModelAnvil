"""A real browser on an emulated phone runs an evaluation through the phone page (experimental phone helper).

Sets up a fresh installation in <work dir>, imports a model, evaluates it once on this computer's
CPU for reference, starts the phone link (its own process, like the desktop app does), and drives
the phone page in Chromium with phone emulation (scripts/phone_browser_check.mjs): it pairs by
typing the code, waits until the page says it is ready, then gets an evaluation queued on its
pool. The check passes when every answer matches the CPU run exactly, the page stops working
when the (emulated) charger is unplugged, and the case it was on goes back to the computer.

Usage (needs torch, transformers, safetensors, tokenizers; Node with Playwright and Chromium):
    python scripts/phone_browser_check.py <model dir | tiny> <new work dir> [--cases 6] [--screens <dir>]
Writes <work dir>/results.json; screenshots go to --screens.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('model')
parser.add_argument('work')
parser.add_argument('--cases', type=int, default=6)
parser.add_argument('--max-tokens', type=int, default=8)
parser.add_argument('--screens', help='folder for screenshots of the phone page')
args = parser.parse_args()
WORK = Path(args.work).resolve()
if WORK.exists() and any(WORK.iterdir()):
    raise SystemExit('Use a new, empty work directory.')
(WORK / 'home').mkdir(parents=True)
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
FLAGS = {'MODELANVIL_EXPERIMENTAL_PHONE_HELPER': '1', 'HF_HUB_OFFLINE': '1'}
os.environ.update(FLAGS, MODELANVIL_HOME=str(WORK / 'home'), DJANGO_SETTINGS_MODULE='modelanvil.settings')


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


import django  # noqa: E402
django.setup()
from django.core.management import call_command  # noqa: E402
from django.utils import timezone  # noqa: E402

call_command('migrate', verbosity=0)
from modelanvil.artifacts.models import Artifact  # noqa: E402
from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact  # noqa: E402
from modelanvil.budgets.models import BudgetPolicy  # noqa: E402
from modelanvil.compute import phone_eval, phone_service  # noqa: E402
from modelanvil.compute.models import PhoneHelper  # noqa: E402
from modelanvil.core.tenancy import set_active_project, set_active_tenant  # noqa: E402
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key  # noqa: E402
from modelanvil.jobs.executor import execute_one  # noqa: E402
from modelanvil.jobs.models import Worker, WorkerPool  # noqa: E402
from modelanvil.runners.eval_worker import BUILD_DIGEST, CONTRACT_DIGEST, queue_evaluation  # noqa: E402
from modelanvil.runners.model_catalog import filename_allowed, publish_files  # noqa: E402
from modelanvil.runners.models import EvaluationRun, EvaluationSuite, EvaluationSuiteVersion  # noqa: E402
from modelanvil.runners.training.managed_executor import managed_executor  # noqa: E402

if args.model == 'tiny':
    from modelanvil.runners.training.test_scale_runtime import tiny_model
    MODEL = tiny_model(WORK / 'tiny-llama', vocab_texts=['say the quick brown fox jumps over the lazy dog'] * 20)
else:
    MODEL = Path(args.model).resolve()

tenant = Tenant.objects.create(slug='phone-check', name='Phone check')
set_active_tenant(tenant.pk)
team = Team.objects.create(tenant_id=tenant.pk, name='Team', slug='team')
project = Project.objects.create(tenant_id=tenant.pk, team=team, name='Phone check', slug='check')
set_active_project(project.pk)
secret, hashed = generate_api_key()
ApiKey.objects.create(tenant=tenant, name='admin', role=Role.ADMIN, secret_hash=hashed)
(WORK / 'admin-key.txt').write_text(secret)


def store(raw, media='application/octet-stream'):
    artifact = Artifact.objects.create(tenant_id=tenant.pk, project_id=project.pk, storage_location_id='local', object_key=f'check/{uuid.uuid4()}',
                                       sha256=hashlib.sha256(raw).hexdigest(), byte_size=len(raw), media_type=media)
    upload_staged_artifact(artifact, io.BytesIO(raw), backend=artifact_storage_backend())
    return {'artifact_id': str(artifact.artifact_id), 'sha256': artifact.sha256, 'byte_size': artifact.byte_size}


log(f'Importing {MODEL.name}')
files = {p.name: store(p.read_bytes()) for p in MODEL.iterdir() if p.is_file() and filename_allowed(p.name)}
base = publish_files(files, tenant=tenant.pk, project=project.pk, name=MODEL.name, source={'repo_id': f'local/{MODEL.name}', 'revision': 'local'},
                     format='safetensors', license_expression='apache-2.0')
prompts = ['say fox', 'say the quick', 'brown lazy dog', 'the', 'quick brown', 'jumps over', 'lazy fox dog', 'say dog'][:args.cases]
suite = EvaluationSuite.objects.create(tenant_id=tenant.pk, project_id=project.pk, name='Phone check')
version = EvaluationSuiteVersion.objects.create(tenant_id=tenant.pk, project_id=project.pk, suite=suite, revision_no=1, scorer_type='exact_match',
    protected_role='protected_eval', cases=[{'case_id': f'c{i}', 'input_prompt': p, 'expected_output': 'fox', 'slice': 'all'} for i, p in enumerate(prompts)])


def evaluation(pool):
    run = EvaluationRun.objects.create(tenant_id=tenant.pk, project_id=project.pk, suite_version=version, candidate_model_version=base, status='pending')
    policy = BudgetPolicy.objects.create(tenant_id=tenant.pk, name=f'cases {pool.pk}', period='lifetime', unit='evaluation_cases', limit_amount=1000)
    return queue_evaluation(run, pool=pool, policy=policy, max_tokens=args.max_tokens)


log('Reference: the same evaluation on this computer')
cpu_pool = WorkerPool.objects.create(tenant_id=tenant.pk, name='This computer (CPU)', queue_name='cpu', status='active')
cpu = Worker.objects.create(tenant_id=tenant.pk, name='cpu', pool=cpu_pool, slots=1, status='available', last_heartbeat_at=timezone.now(),
                            capabilities={'evaluation_runtime': CONTRACT_DIGEST, 'evaluation_build': BUILD_DIGEST, 'memory_bytes': 8 << 30})
reference = evaluation(cpu_pool)
started = time.time()
execute_one(cpu, managed_executor)
reference.refresh_from_db()
cpu_seconds = time.time() - started
if reference.status != 'completed':
    raise SystemExit(f'Reference evaluation {reference.status}')
expected = {r.case_id: r.candidate_output for r in reference.case_results.all()}

with socket.socket() as probe:
    probe.bind(('127.0.0.1', 0))
    port = probe.getsockname()[1]
log(f'Starting the phone link on port {port}')
link_log = open(WORK / 'phone-link.log', 'w')
link = subprocess.Popen([sys.executable, str(REPO / 'manage.py'), 'run_phone_link', '--host', '127.0.0.1', '--port', str(port)],
                        env={**os.environ}, stdout=link_log, stderr=subprocess.STDOUT, cwd=str(REPO))
try:
    for _ in range(200):
        state = phone_service.read_link_state() or {}
        if state.get('running') and state.get('port') == port:
            break
        if link.poll() is not None:
            raise SystemExit('The phone link exited; see phone-link.log')
        time.sleep(0.1)
    code = phone_service.new_pairing(tenant=tenant.pk)['code']
    signal_dir = WORK / 'signals'
    signal_dir.mkdir()
    screens = Path(args.screens).resolve() if args.screens else WORK / 'screens'
    screens.mkdir(parents=True, exist_ok=True)
    log('Opening the phone page in Chromium (phone emulation)')
    browser = subprocess.Popen(['node', str(REPO / 'scripts' / 'phone_browser_check.mjs'), f'https://127.0.0.1:{port}/', code, str(signal_dir),
                                str(screens), str(len(prompts))], cwd=str(REPO), stdout=open(WORK / 'browser.log', 'w'), stderr=subprocess.STDOUT)
    for _ in range(600):
        phone = PhoneHelper.objects.first()
        if phone and phone.last_state.get('runtime_ok') and phone.last_state.get('reason') == 'ready':
            break
        if browser.poll() is not None:
            raise SystemExit('The browser exited early; see browser.log')
        time.sleep(0.2)
    else:
        raise SystemExit('The phone page never reported ready; see browser.log')
    log(f'Phone ready: {phone.name}. Queueing the evaluation on its pool')
    phone_pool = WorkerPool.objects.get(pk=Worker.objects.get(pk=phone.worker_id).pool_id)
    started = time.time()
    remote = evaluation(phone_pool)
    for _ in range(1800):
        remote.refresh_from_db()
        if remote.status in ('completed', 'failed', 'cancelled'):
            break
        time.sleep(0.2)
    phone_seconds = time.time() - started
    (signal_dir / 'evaluation-done').write_text(remote.status)
    try:
        browser.wait(240)
    except subprocess.TimeoutExpired:
        browser.kill()
        browser.wait()
    answers = {r.case_id: r.candidate_output for r in remote.case_results.all()}
    unplug = json.loads((signal_dir / 'unplug.json').read_text()) if (signal_dir / 'unplug.json').exists() else {}
    phone.refresh_from_db()
    results = {
        'model': MODEL.name, 'cases': len(prompts), 'max_tokens': args.max_tokens, 'runtime': phone_eval.RUNTIME_ID,
        'reference': {'status': reference.status, 'seconds': round(cpu_seconds, 1), 'answers': expected},
        'phone': {'status': remote.status, 'seconds': round(phone_seconds, 1), 'answers': answers, 'device': remote.protocol_ref['pins']['device'],
                  'evidence': remote.protocol_ref.get('execution_evidence', {}).get('source'), 'last_state': phone.last_state},
        'identical_answers': answers == expected, 'unplug': unplug, 'browser_exit': browser.returncode,
    }
    (WORK / 'results.json').write_text(json.dumps(results, indent=2))
    print(json.dumps({k: v for k, v in results.items() if k not in ('reference', 'phone')}, indent=2))
    print('phone:', results['phone']['status'], results['phone']['seconds'], 's; computer:', results['reference']['seconds'], 's')
    ok = (results['identical_answers'] and remote.status == 'completed' and browser.returncode == 0
          and unplug.get('stopped') and unplug.get('returned') and unplug.get('resumed'))
    raise SystemExit(0 if ok else 1)
finally:
    link.terminate()
    link.wait(10)
