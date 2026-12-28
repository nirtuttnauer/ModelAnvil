#!/usr/bin/env python3
"""Fill a fresh ModelAnvil installation with made-up work, using the released code of any version.

    python scripts/upgrade_sample.py build --app <checkout of a release> --out testdata/releases/<version>
    python scripts/upgrade_sample.py check testdata/releases/<version>/sqlite

`build` runs once per release and its result is stored in the repository. `check` upgrades a copy with the code
of this checkout and fails when a record is missing or the model answers differently. Both use SQLite, or the
empty PostgreSQL database named by DATABASE_NAME and its companions when DATABASE_ENGINE=postgresql.

The sample is what upgrade tests start from: a person with a workspace, a dataset, a model trained on this
computer, an evaluation, a deployment and a conversation, plus a build and a failure report in versions that
have them. Everything goes through that version's API where it has one. The text is written in this file and
contains nothing about real people.

This file runs against old code, so it imports only what every version since 0.2.0 has and checks for the rest.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from importlib.util import find_spec
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
KEY = 'mkv_dev_master_key_for_local_testing_12345'  # the public development key every checkout prints
PROMPT = 'The kettle '
ANSWER_TOKENS = 12
STEPS = 400
DUMPS = {'sqlite': 'modelanvil.db', 'postgresql': 'modelanvil.sql'}
# Tables whose rows describe the installed version or a passing moment, not anyone's work. Every other row must survive.
VERSION_TABLES = {'auth_permission', 'django_content_type', 'django_migrations', 'live_livechange'}
TOPICS = ('kettle', 'lamp', 'ladder', 'basket', 'garden', 'window', 'bicycle', 'umbrella')
SENTENCES = [f'The {thing} is {state}.' for thing in TOPICS for state in ('ready', 'clean', 'near the door', 'on the top shelf', 'blue and round')]


class Api:
    """The version's own HTTP API, called in process."""

    def __init__(self, client, headers):
        self.client, self.headers = client, headers

    def call(self, method, path, body=None, expect=(200, 201), **extra):
        for _ in range(60):
            response = getattr(self.client, method)(path, data=json.dumps(body) if body is not None else None,
                                                    content_type='application/json', **self.headers, **extra)
            if response.status_code != 400 or b'device is busy in another' not in response.content:
                break
            time.sleep(1)  # another program on this computer is using a model
        if response.status_code not in expect:
            raise SystemExit(f'{method.upper()} {path} -> {response.status_code}: {response.content[:800]!r}')
        return response.json() if response.content else None

    def get(self, path, **extra):
        return self.call('get', path, **extra)

    def post(self, path, body=None, **extra):
        return self.call('post', path, body or {}, **extra)


def _make(model, **fields):
    names = {f.attname for f in model._meta.concrete_fields} | {f.name for f in model._meta.concrete_fields}
    return model.objects.create(**{k: v for k, v in fields.items() if k in names})


def _dataset(tenant, project):
    from modelanvil.artifacts.models import Artifact, Dataset
    from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
    from modelanvil.data.publication import publish_prepared_dataset
    rows = [{'schema_version': '1.0', 'sample_id': str(uuid.uuid5(uuid.NAMESPACE_URL, f'upgrade-sample/{index}')),
             'source_group_id': hashlib.sha256(text.encode()).hexdigest()[:16], 'blocks': [{'block_id': 'text', 'type': 'text', 'text': text}],
             'provenance': {'source_snapshot_ref': 'scripts/upgrade_sample.py', 'source_record_key': str(index), 'content_sha256': hashlib.sha256(text.encode()).hexdigest()}}
            for index, text in enumerate(SENTENCES)]
    raw = b''.join(json.dumps(row).encode() + b'\n' for row in rows)
    artifact = _make(Artifact, tenant_id=tenant, project_id=project, storage_location_id='local', object_key='upgrade-sample.jsonl',
                     sha256=hashlib.sha256(raw).hexdigest(), byte_size=len(raw), media_type='application/x-ndjson')
    upload_staged_artifact(artifact, io.BytesIO(raw), backend=artifact_storage_backend())
    dataset = _make(Dataset, tenant_id=tenant, project_id=project, name='Household sentences', description='Forty made-up sentences.')
    publish_prepared_dataset(dataset, artifact, validation_percent=20, test_percent=20)


def _train(api, tenant, project, steps):
    from modelanvil.budgets.models import BudgetPolicy
    from modelanvil.jobs.executor import execute_claim
    from modelanvil.jobs.models import Worker, WorkerPool, claim_job
    from modelanvil.runners.models import ModelVersion, RunnerManifest, TrainingRun
    from modelanvil.runners.training import runtime
    from modelanvil.runners.training.executor import training_worker_executor
    base = api.post('/api/v1/model-versions/initialize-cpu/', {'name': 'Household helper', 'seed': 42, 'profile': 'cpu-character'})
    base_version = ModelVersion.all_objects.get(pk=base['model_version']['id'])
    manifest = runtime.runner_manifest()
    runner = _make(RunnerManifest, tenant_id=tenant, project_id=project, name='CPU character SFT', version='1', manifest=manifest,
                   digest=runtime.digest(manifest), compatibility={'contract_digest': runtime.CONTRACT_DIGEST})
    pool = _make(WorkerPool, tenant_id=tenant, name='Local CPU', queue_name='cpu-local')
    worker = _make(Worker, tenant_id=tenant, name='Sample computer (CPU)', pool=pool, slots=1,
                   capabilities={'training_runtime': runtime.CONTRACT_DIGEST, 'memory_bytes': runtime.LIMITS['memory_bytes']})
    policy = _make(BudgetPolicy, tenant_id=tenant, name='Local training steps', period='lifetime', unit='training_steps', limit_amount=2000)
    revisions = api.get('/api/v1/dataset-revisions/')
    revision = (revisions['results'] if isinstance(revisions, dict) else revisions)[0]
    plan = {'recipe_type': 'full_sft', 'tokenizer_version': base['tokenizer']['id'], 'base_model_version': base_version.pk,
            'dataset_revision': revision['id'], 'runner_manifest': runner.pk, 'pool': pool.pk, 'budget_policy_id': str(policy.policy_id), 'total_steps': steps}
    preflight = api.post('/api/v1/training-runs/preflight/', plan)
    if preflight.get('status') != 'approved':
        raise SystemExit(json.dumps(preflight, indent=1)[:3000])
    run = api.post('/api/v1/training-runs/', {**plan, 'preflight_token': preflight['preflight_token']}, HTTP_IDEMPOTENCY_KEY='upgrade-sample')
    outcome = execute_claim(worker, claim_job(worker), training_worker_executor)
    if outcome['status'] != 'succeeded':
        raise SystemExit(f'The sample model did not train: {outcome}')
    return run['run_id'], str(base_version.model_version_id), str(TrainingRun.all_objects.get(run_id=run['run_id']).output_model_version.model_version_id)


def _evaluate(api, base, trained):
    from modelanvil.runners.models import ModelVersion
    cases = [{'case_id': f'case-{index}', 'input_prompt': f'The {thing} is ', 'expected_output': 'ready.', 'slice': 'all',
              'source_group_id': hashlib.sha256(thing.encode()).hexdigest()[:16]} for index, thing in enumerate(TOPICS)]
    suite = api.post('/api/v1/evaluation-suites/register-cpu/', {'name': 'Household check', 'cases': cases, 'scorer_type': 'exact_match', 'protected_role': 'protected_eval'})
    versions = [ModelVersion.all_objects.get(model_version_id=value).pk for value in (trained, base)]
    evaluation = api.post('/api/v1/evaluation-runs/', {'suite_version': suite['id'], 'candidate_model_version': versions[0], 'baseline_model_version': versions[1]})
    # 0.2.0 and 0.2.1 can't score an evaluation on PostgreSQL. Their people have it waiting, so the sample has too.
    old = engine() == 'postgresql' and not find_spec('modelanvil.builds')
    api.post(f"/api/v1/evaluation-runs/{evaluation['run_id']}/execute/", {'max_tokens': 8}, expect=(500,) if old else (200, 201))
    return evaluation['run_id'], not old


def answer(api, model='sample-helper'):
    reply = api.post('/api/v1/inference/chat/completions', {'model': model, 'messages': [{'role': 'user', 'content': PROMPT}],
                                                            'max_tokens': ANSWER_TOKENS, 'temperature': 0, 'device': 'cpu'})
    return reply['choices'][0]['message']['content']


def _build(tenant, project, name, status, step, **fields):
    """A build's own record. Its steps need a downloaded teacher model, so the sample stores one instead of running it."""
    from modelanvil.builds import pipeline
    from modelanvil.builds.models import STEPS as BUILD_STEPS, ModelBuild
    done = BUILD_STEPS.index(step)
    steps = [{**item, 'state': 'done' if index < done or status == 'completed' else 'running' if index == done and status == 'running' else 'pending'}
             for index, item in enumerate(pipeline.initial_steps('classify'))]
    return ModelBuild.all_objects.create(tenant_id=tenant, project_id=project, name=name, status=status, step=step, steps=steps, created_by='sample',
        spec={'name': name, 'task': 'classify', 'labels': ['ready', 'not ready'], 'language': 'English'},
        examples=[{'input': text, 'target': 'ready', 'status': 'verified', 'split': 'train'} for text in SENTENCES[:4]], **fields)


def fill(api, tenant, project, steps=STEPS):
    """Everything the upgrade tests look for. Returns where to find it again."""
    _dataset(tenant, project)
    run, base, trained = _train(api, tenant, project, steps)
    evaluation, scored = _evaluate(api, base, trained)
    api.post('/api/v1/deployments/', {'name': 'sample-helper', 'model_version': trained, 'max_tokens': ANSWER_TOKENS})
    conversation = api.post('/api/v1/chat-conversations/', {'title': 'About the kettle', 'configuration': {'model': trained, 'max_tokens': ANSWER_TOKENS},
                                                            'messages': [{'role': 'user', 'content': PROMPT}, {'role': 'assistant', 'content': 'is ready.'}]})
    records = {'conversation': f"/api/v1/chat-conversations/{conversation['conversation_id']}/", 'dataset': '/api/v1/datasets/', 'training run': f'/api/v1/training-runs/{run}/', 'evaluation': f'/api/v1/evaluation-runs/{evaluation}/',
               'model versions': '/api/v1/model-versions/',
               'deployment': '/api/v1/deployments/', 'people': '/api/v1/memberships/'}
    if scored:
        records['evaluation cases'] = f'/api/v1/evaluation-runs/{evaluation}/cases/'
    if find_spec('modelanvil.builds'):
        build = _build(tenant, project, 'sample-build', 'completed', 'deploy', training_run=run, result={'trained_model': trained, 'base_model': base})
        records['build'] = f'/api/v1/model-builds/{build.build_id}/'
    if find_spec('modelanvil.runners.failure_inbox'):
        failure = api.post('/api/v1/failures/', {'deployment': 'sample-helper', 'messages': [{'role': 'user', 'content': PROMPT}],
                                                 'reply': 'It is green.', 'reason': 'wrong'})
        records['failure report'] = f"/api/v1/failures/{failure['failure_id']}/" if 'failure_id' in failure else '/api/v1/failures/'
    for path in records.values():
        api.get(path)
    return {'records': records, 'deployment': 'sample-helper', 'prompt': PROMPT, 'answer': answer(api)}


def table_counts():
    from django.db import connection
    with connection.cursor() as cursor:
        names = sorted(connection.introspection.table_names(cursor))
        counts = {}
        for name in names:
            cursor.execute(f'SELECT COUNT(*) FROM {connection.ops.quote_name(name)}')
            counts[name] = cursor.fetchone()[0]
    return counts


def connect():
    """The sample workspace's owner, signed in. Django must be set up."""
    from django.test import Client
    from modelanvil.core.tenancy import set_active_tenant
    from modelanvil.identity.models import Project
    project = Project.objects.order_by('created_at').first()
    set_active_tenant(project.tenant_id)
    api = Api(Client(HTTP_HOST='localhost'), {'HTTP_AUTHORIZATION': f'Bearer {KEY}', 'HTTP_X_PROJECT_ID': str(project.pk)})
    return api, project.tenant_id, project.pk


def _migrate():
    import django
    django.setup()
    from django.core.management import call_command
    call_command('migrate', verbosity=0)


def fill_installation(steps: int) -> dict:
    """Runs in its own process, with the release's code first on the path."""
    _migrate()
    from django.core.management import call_command
    with open(os.devnull, 'w') as quiet:
        call_command('bootstrap_dev', verbosity=0, stdout=quiet)
    return {**fill(*connect(), steps), 'row_counts': table_counts()}


def _run(app: Path, home: Path, *arguments: str, stdin: str = '') -> dict:
    """Run this file in its own process with the code in ``app`` and the data in ``home``."""
    environment = {**os.environ, 'MODELANVIL_HOME': str(home), 'DJANGO_SETTINGS_MODULE': 'modelanvil.settings', 'PYTHONPATH': str(app),
                   'MODELANVIL_OFFLINE': '1', 'LOG_LEVEL': 'ERROR', 'MODELANVIL_EVENT_STDOUT_LEVEL': 'ERROR'}
    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), *arguments], cwd=app, env=environment, input=stdin,
                          capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f'{arguments[0][2:].capitalize()} failed for the sample:\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}')
    return json.loads(done.stdout.strip().splitlines()[-1])


def build(app: Path, home: Path, *, steps: int = STEPS) -> dict:
    """Fill ``home`` with the code in ``app``."""
    return _run(app, home, '--fill', str(steps))


def engine() -> str:
    return 'postgresql' if os.environ.get('DATABASE_ENGINE') == 'postgresql' else 'sqlite'


def _postgres():
    import psycopg
    return psycopg.connect(dbname=os.environ['DATABASE_NAME'], user=os.environ['DATABASE_USER'], password=os.environ.get('DATABASE_PASSWORD', ''),
                           host=os.environ.get('DATABASE_HOST', 'localhost'), port=os.environ.get('DATABASE_PORT', '5432'), autocommit=True)


def _dump(home: Path) -> Path:
    if engine() == 'sqlite':
        return home / DUMPS['sqlite']
    # INSERT statements, because the upgrade test has a database connection but not always PostgreSQL's own tools.
    done = subprocess.run(['pg_dump', '--no-owner', '--no-privileges', '--inserts', '--rows-per-insert=200', '-h', os.environ.get('DATABASE_HOST', 'localhost'),
                           '-p', os.environ.get('DATABASE_PORT', '5432'), '-U', os.environ['DATABASE_USER'], os.environ['DATABASE_NAME']],
                          env={**os.environ, 'PGPASSWORD': os.environ.get('DATABASE_PASSWORD', '')}, capture_output=True, text=True, check=True)
    out = home / DUMPS['postgresql']
    # Lines that start with a backslash are commands for psql, not SQL.
    out.write_text(''.join(line for line in done.stdout.splitlines(keepends=True) if not line.startswith(('\\restrict', '\\unrestrict'))), encoding='utf-8')
    return out


def save(app: Path, out: Path) -> dict:
    """Make the sample of the release in ``app`` and store it, packed, with its manifest."""
    with tempfile.TemporaryDirectory(prefix='modelanvil-sample-') as temporary:
        home = Path(temporary)
        facts = build(app, home)
        dump = _dump(home)
        folder = out / engine()
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        packed = folder / 'sample.tar.xz'
        with tarfile.open(packed, 'w:xz') as archive:
            archive.add(dump, dump.name)
            for name in ('storage', 'artifacts'):
                if (home / name).exists():
                    archive.add(home / name, name)
        manifest = {'version': (app / 'VERSION').read_text().strip(), 'database': engine(), 'sha256': hashlib.sha256(packed.read_bytes()).hexdigest(), **facts}
        (folder / 'manifest.json').write_text(json.dumps(manifest, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    return manifest


def unpack(sample: Path, home: Path) -> dict:
    """Put a stored sample in ``home``, and in the empty PostgreSQL database if that is what it was made on."""
    manifest = json.loads((sample / 'manifest.json').read_text(encoding='utf-8'))
    if hashlib.sha256((sample / 'sample.tar.xz').read_bytes()).hexdigest() != manifest['sha256']:
        raise SystemExit(f'{sample} was changed after it was made. Get it from the repository again.')
    if manifest['database'] != engine():
        raise SystemExit(f'{sample} holds a {manifest["database"]} database, and the settings are for {engine()}.')
    with tarfile.open(sample / 'sample.tar.xz') as archive:
        archive.extractall(home, filter='data')
    if engine() == 'postgresql':
        with _postgres() as connection:
            connection.execute((home / DUMPS['postgresql']).read_text(encoding='utf-8'))
    return manifest


def upgraded(facts: dict) -> dict:
    """Runs in its own process: upgrade, then look at everything the sample recorded."""
    _migrate()
    counts = table_counts()  # before asking the model, which records the request
    problems = [f'{table}: {before} rows before the upgrade, {counts.get(table, "no table")} after'
                for table, before in facts['row_counts'].items() if table not in VERSION_TABLES and counts.get(table) != before]
    api, _, _ = connect()
    for name, path in facts['records'].items():
        try:
            found = api.get(path)
            if not (found.get('results', True) if isinstance(found, dict) else found):
                problems.append(f'{name}: {path} is empty')
        except SystemExit as error:
            problems.append(f'{name}: {error}')
    try:
        reply = answer(api, facts['deployment'])
        if reply != facts['answer']:
            problems.append(f'The deployed model answered {facts["answer"]!r} before the upgrade and {reply!r} after')
    except SystemExit as error:
        problems.append(f'The deployed model: {error}')
    return {'problems': problems, 'records': len(facts['records']), 'tables': len(facts['row_counts'])}


def look(home: Path, facts: dict) -> dict:
    """Upgrade the workspace in ``home`` with this checkout. An empty ``problems`` means everything in ``facts`` is there."""
    return _run(HERE, home, '--upgrade', stdin=json.dumps(facts))


def migrate(home: Path) -> dict:
    """Only change the database, as an update that then fails to start does."""
    return _run(HERE, home, '--migrate')


def check(sample: Path, home: Path) -> dict:
    """Upgrade a copy of a stored sample."""
    return look(home, unpack(sample, home))


def main(argv=None):
    if argv is None and sys.argv[1:2] in (['--fill'], ['--upgrade'], ['--migrate']):
        # Python put this file's own folder first on the path; the release's code must win.
        sys.path[:] = [path for path in sys.path if Path(path or '.').resolve() != Path(__file__).resolve().parent]
        if sys.argv[1] == '--fill':
            print(json.dumps(fill_installation(int(sys.argv[2]))))
        elif sys.argv[1] == '--upgrade':
            print(json.dumps(upgraded(json.load(sys.stdin))))
        else:
            _migrate()
            print(json.dumps({'migrated': True}))
        return 0
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    make = commands.add_parser('build', help='Make the sample of a release with that release\'s own code.')
    make.add_argument('--app', type=Path, required=True, help='a checkout of the release')
    make.add_argument('--out', type=Path, required=True, help='testdata/releases/<version>')
    look = commands.add_parser('check', help='Upgrade a copy of a stored sample with this checkout and look for losses.')
    look.add_argument('sample', type=Path)
    options = parser.parse_args(argv)
    if options.command == 'build':
        manifest = save(options.app.resolve(), options.out)
        print(f"{manifest['version']} on {manifest['database']}: {sum(manifest['row_counts'].values())} rows, {len(manifest['records'])} records to open.")
        return 0
    with tempfile.TemporaryDirectory(prefix='modelanvil-sample-') as temporary:
        result = check(options.sample, Path(temporary))
    print('\n'.join(result['problems']) or f"Upgraded: {result['tables']} tables, {result['records']} records and the model's answer are as before.")
    return 1 if result['problems'] else 0


if __name__ == '__main__':
    sys.exit(main())
