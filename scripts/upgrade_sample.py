#!/usr/bin/env python3
"""Fill a fresh ModelAnvil installation with made-up work, using the released code of any version.

    python scripts/upgrade_sample.py build --app <checkout of a release> --out <folder>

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
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

KEY = 'mkv_dev_master_key_for_local_testing_12345'  # the public development key every checkout prints
PROMPT = 'The kettle '
ANSWER_TOKENS = 12
STEPS = 400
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
    api.post(f"/api/v1/evaluation-runs/{evaluation['run_id']}/execute/", {'max_tokens': 8})
    return evaluation['run_id']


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
    from importlib.util import find_spec
    _dataset(tenant, project)
    run, base, trained = _train(api, tenant, project, steps)
    evaluation = _evaluate(api, base, trained)
    api.post('/api/v1/deployments/', {'name': 'sample-helper', 'model_version': trained, 'max_tokens': ANSWER_TOKENS})
    records = {'dataset': '/api/v1/datasets/', 'training run': f'/api/v1/training-runs/{run}/', 'evaluation': f'/api/v1/evaluation-runs/{evaluation}/',
               'evaluation cases': f'/api/v1/evaluation-runs/{evaluation}/cases/', 'model versions': '/api/v1/model-versions/',
               'deployment': '/api/v1/deployments/', 'people': '/api/v1/memberships/'}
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


def fill_installation(steps: int) -> dict:
    """Runs in its own process, with the release's code first on the path."""
    import django
    django.setup()
    from django.core.management import call_command
    call_command('migrate', verbosity=0)
    with open(os.devnull, 'w') as quiet:
        call_command('bootstrap_dev', verbosity=0, stdout=quiet)
    return {**fill(*connect(), steps), 'row_counts': table_counts()}


def build(app: Path, home: Path, *, steps: int = STEPS) -> dict:
    """Fill ``home`` with the code in ``app``."""
    environment = {**os.environ, 'MODELANVIL_HOME': str(home), 'DJANGO_SETTINGS_MODULE': 'modelanvil.settings', 'PYTHONPATH': str(app),
                   'MODELANVIL_OFFLINE': '1', 'LOG_LEVEL': 'ERROR', 'MODELANVIL_EVENT_STDOUT_LEVEL': 'ERROR'}
    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--fill', str(steps)], cwd=app, env=environment,
                          capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f'Filling the sample failed:\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}')
    return json.loads(done.stdout.strip().splitlines()[-1])


def main(argv=None):
    if argv is None and sys.argv[1:2] == ['--fill']:
        # Python put this file's own folder first on the path; the release's code must win.
        sys.path[:] = [path for path in sys.path if Path(path or '.').resolve() != Path(__file__).resolve().parent]
        print(json.dumps(fill_installation(int(sys.argv[2]))))
        return
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    make = commands.add_parser('build', help='Fill a fresh installation with a release\'s own code.')
    make.add_argument('--app', type=Path, required=True)
    make.add_argument('--out', type=Path, required=True)
    options = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix='modelanvil-sample-') as temporary:
        print(json.dumps(build(options.app.resolve(), Path(temporary)), indent=1))


if __name__ == '__main__':
    main()
