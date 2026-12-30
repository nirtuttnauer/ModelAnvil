"""Carry one build in a process of its own and break something at a chosen step (used by test_faults.py).

    python -m modelanvil.builds.fault_run HOME prepare              a build stopped before every step, one copy each
    python -m modelanvil.builds.fault_run HOME run [STEP FAULT]     carry the build in HOME to its end; prints JSON

The database, the API, the dataset upload and the three providers (teacher, base and trained model, over HTTP) are real.
Training and deploying are stand-ins that keep their records in a file, as the real ones do in the database: starting
the same training again gives the same run.

Where a fault strikes: in the middle of a step that asks models questions. In the other steps a full disk refuses the
first thing they write, and every other fault comes after their work and before it is saved, which is the worst moment.
"""
from __future__ import annotations

import contextlib
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import sys
import threading
from unittest.mock import patch

FAULTS = ('kill', 'network', 'disk_full', 'disk_nearly_full', 'clock_forward', 'clock_back')
ASKING = ('test', 'write', 'evaluate')  # the steps that ask models questions
QUESTIONS_FIRST = 25  # a fault in those strikes at this question
LABELS = ('billing', 'bugs', 'other')


class Faults:
    """What goes wrong, when, and whether it is still going on."""

    def __init__(self, step, fault):
        self.step, self.fault = step, fault
        self.active = self.done = False
        self.questions = self.refused = 0
        self.moved = timedelta()

    def strike(self):
        if self.done or not self.fault:
            return
        self.done = True
        if self.fault == 'kill':
            os.kill(os.getpid(), signal.SIGKILL)
        elif self.fault == 'clock_forward':
            self.moved = timedelta(days=4)  # a laptop closed over a long weekend; the build's key lasts three days
        elif self.fault == 'clock_back':
            self.moved = -timedelta(hours=5)
        else:
            self.active = True

    def disk_is_full(self):
        return self.active and self.fault.startswith('disk')

    def refuses_writes(self):
        """On a nearly full disk one large write fails and the small ones after it still fit."""
        return self.disk_is_full() and (self.fault == 'disk_full' or not self.refused)


@contextlib.contextmanager
def providers(faults):
    """Three connected models answering over HTTP. While the network is down they hang up without a word."""
    from modelanvil.builds import tests
    from modelanvil.builds.tests import fake_chat
    tests.WORDS = itertools.count(os.getpid() * 1000)  # a restarted teacher does not begin its messages anew
    answers = {'teacher': fake_chat(), 'trained': fake_chat(), 'base': fake_chat(trained=False)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if faults.current in ASKING and faults.current == faults.step:
                faults.questions += 1
                if faults.questions == QUESTIONS_FIRST:
                    faults.strike()
            if faults.active and faults.fault == 'network':
                faults.refused += 1
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            text = answers[body['model']](body['messages'], body['max_tokens'], body['temperature'])
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            for chunk in ({'choices': [{'delta': {'content': text}, 'finish_reason': None}]}, {'choices': [{'delta': {}, 'finish_reason': 'stop'}]},
                          {'choices': [], 'usage': {'prompt_tokens': 5, 'completion_tokens': 2, 'total_tokens': 7}}):
                self.wfile.write(('data: ' + json.dumps({**chunk, 'model': body['model']}) + '\r\n\r\n').encode())
            self.wfile.write(b'data: [DONE]\r\n\r\n')

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
    finally:
        server.shutdown()
        server.server_close()


class Records:
    """Training runs and deployments, kept outside the process like the real ones."""

    def __init__(self, home):
        self.path = home / 'stand-in.json'

    def read(self):
        return json.loads(self.path.read_text()) if self.path.exists() else {'runs': {}, 'polls': 0, 'deployed': []}

    def write(self, value):
        self.path.write_text(json.dumps(value))

    def start_fine_tune(self, ctx, args):
        value = self.read()
        run = value['runs'].setdefault(str(args['dataset_revision']), f'run-{len(value["runs"]) + 1}')
        self.write(value)
        return {'run': {'run_id': run}, 'steps': 30}

    def get_training_run(self, ctx, args):
        value = self.read()
        value['polls'] += 1
        self.write(value)
        return {'status': 'completed' if value['polls'] > 1 else 'running', 'current_step': 3, 'total_steps': 30, 'latest_loss': 0.4}

    def deploy_model(self, ctx, args):
        value = self.read()
        value['deployed'].append(args['model_version'])
        self.write(value)
        return {}


@contextlib.contextmanager
def world(home, faults):
    """Everything around the build: settings, providers, stand-ins and the fault."""
    from django.conf import settings
    from django.db import OperationalError, connection
    from django.test import override_settings
    from django.utils import timezone

    from modelanvil.agent_access import tools
    from modelanvil.artifacts import storage
    from modelanvil.builds import asking, needs, pipeline
    from modelanvil.builds.steps import train
    from modelanvil.builds.models import ModelBuild
    from modelanvil.identity.models import Project
    from modelanvil.runners import external_inference

    project = Project.all_objects.first()
    scope, records, real_now = f'{project.tenant_id}:{project.pk}', Records(home), timezone.now
    faults.current = None

    def full(execute, sql, params, many, context):
        if faults.refuses_writes() and sql.lstrip().upper().startswith(('INSERT', 'UPDATE')):
            faults.refused += 1
            raise OperationalError('database or disk is full')
        return execute(sql, params, many, context)

    def broken(step, work):
        def run(build, ctx):
            faults.current = step
            try:
                here, disk = step == faults.step and step not in ASKING, (faults.fault or '').startswith('disk')
                if here and disk:
                    faults.strike()  # before the work, so the first thing the step writes is refused
                work(build, ctx)
                if here and not disk:
                    faults.strike()
            finally:
                faults.current = None
        return run

    with providers(faults) as endpoint, contextlib.ExitStack() as stack:
        stack.enter_context(override_settings(
            DEBUG=True, ALLOWED_HOSTS=['*'],
            MODELANVIL={**settings.MODELANVIL, 'artifact_backend': 'filesystem', 'artifact_root': str(home / 'artifacts')},
            MODELANVIL_EXTERNAL_PROVIDERS={scope: {name: {'name': name, 'model': name, 'credential_id': 'key', 'endpoint': endpoint}
                                                   for name in ('teacher', 'trained', 'base')}},
            MODELANVIL_EXTERNAL_PROVIDER_KEYS={scope: {'key': 'not-a-real-key'}}))
        ids = {m['name']: m['id'] for m in external_inference.installed_targets(project.tenant_id, project.pk)}
        for patcher in (
            patch.object(timezone, 'now', lambda: real_now() + faults.moved),
            patch.object(asking, 'RETRY_SECONDS', (0, 0, 0)),
            # The trained and base models are stand-ins over HTTP too, which a build may not ask by itself.
            patch.object(external_inference, 'only_target', lambda *args, **kwargs: contextlib.nullcontext()),
            patch.object(train, 'trained_models', return_value=(ids['trained'], ids['base'])),
            patch.object(needs, '_free', lambda path: (1, 0 if faults.disk_is_full() else 100 * needs.GB)),
            *(patch.object(kind, 'run', broken(step, kind.run)) for step, kind in pipeline.KINDS.items()),
            *(patch.object(tools, name, getattr(records, name)) for name in ('start_fine_tune', 'get_training_run', 'deploy_model')),
        ):
            stack.enter_context(patcher)
        assert storage.artifact_storage_backend()
        # The stand-in provider gets a new port in every process; to the build it is still the teacher that was chosen.
        for build in ModelBuild.all_objects.all():
            ModelBuild.all_objects.filter(pk=build.pk).update(teacher_choice={**build.teacher_choice, 'endpoint': endpoint})
        connection.ensure_connection()
        stack.enter_context(connection.execute_wrapper(full))
        yield ids


def client_for(project):
    from rest_framework.test import APIClient

    from modelanvil.identity.models import ApiKey, Role, generate_api_key
    secret, hashed = generate_api_key()
    ApiKey.objects.create(tenant_id=project.tenant_id, project=project, name='owner', role=Role.ADMIN, secret_hash=hashed)
    client = APIClient()
    client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
    return client


def prepare(home):
    """Run one good build, copying the whole folder before every step."""
    from django.core.management import call_command

    from modelanvil.builds import pipeline
    from modelanvil.builds.models import ModelBuild
    from modelanvil.identity.models import Project, Team, Tenant
    from modelanvil.runners import model_spec
    work = home / 'work'
    call_command('migrate', interactive=False, verbosity=0)
    tenant = Tenant.objects.create(slug='faults', name='Faults')
    team = Team.all_objects.create(tenant_id=tenant.pk, name='team', slug='team')
    project = Project.all_objects.create(tenant_id=tenant.pk, team=team, name='one', slug='one')
    with world(work, Faults(None, None)) as ids:
        client = client_for(project)
        allowed = client.put('/api/v1/privacy/', {'offline': False, 'acquisition_origins': [], 'measurement_retention_days': 30,
                                                  'external_generation_targets': list(ids.values())}, format='json')
        assert allowed.status_code == 200, allowed.content
        spec = {**model_spec.draft('Sort support tickets into billing, bugs and other')['spec'], 'examples': 24}
        started = client.post('/api/v1/model-builds/', {'spec': spec, 'review': 'skip', 'deploy': 'if_better', 'teacher_model': ids['teacher']}, format='json')
        assert started.status_code == 201, started.content
        build = ModelBuild.all_objects.get()
        copied = set()
        while build.status in ('queued', 'running'):
            if build.step not in copied:
                copied.add(build.step)
                from django.db import connection
                connection.close()
                shutil.copytree(work, home / build.step)
            pipeline.advance(build.pk)
            build.refresh_from_db()
        assert build.status == 'completed', build.error


def run(home, step=None, fault=None):
    """Carry the build on as the runner does, lifting the fault once the build has said what is wrong or stopped."""
    from modelanvil.builds import pipeline, progress, verdicts
    from modelanvil.builds.models import ModelBuild
    from modelanvil.identity.models import Project
    faults = Faults(step, fault)
    build = ModelBuild.all_objects.get()
    seen = []
    with world(home, faults):
        client = client_for(Project.all_objects.first())
        for _ in range(60):
            try:
                pipeline.run_due()
            except Exception as exc:  # noqa: BLE001 - run_model_builds logs a bad pass and goes on too
                seen.append({'status': 'pass failed', 'note': str(exc)})
            build = ModelBuild.all_objects.get()
            if faults.active:
                seen.append({'status': build.status, 'step': build.step, 'error': build.error, 'note': progress.step_of(build, build.step)['note']})
                faults.active = False
            if build.status == 'failed':
                seen.append({'status': 'failed', 'step': build.step, 'error': build.error})
                resumed = client.post(f'/api/v1/model-builds/{build.build_id}/resume/', {}, format='json')
                assert resumed.status_code == 200, resumed.content
            elif build.status not in ('queued', 'running'):
                break
            elif build.claimed_until:
                # Nobody works on it: the time until another runner may take it passes.
                from django.utils import timezone
                wait = build.claimed_until - timezone.now()
                seen.append({'status': 'claimed', 'minutes': round(wait.total_seconds() / 60, 1)})
                if wait > progress.CLAIM:
                    break
                faults.moved += wait + timedelta(seconds=1)
        records, rows = Records(home).read(), build.test_examples + build.examples
        return {'struck': faults.done, 'refused': faults.refused, 'seen': seen, 'status': build.status, 'step': build.step, 'error': build.error,
                'examples': sum(e['status'] == 'verified' for e in rows), 'inputs': len({e['input'] for e in rows}),
                'written': len(rows), 'tests': [case['input'] for case in build.test_cases],
                'cases': len(build.result.get('cases') or []), 'verdict': (verdicts.evaluation_of(build) or {}).get('outcome'),
                'deployment': build.result.get('deployment'), 'runs': len(records['runs']), 'deployed': len(set(records['deployed'])),
                'steps': {item['id']: item['state'] for item in build.steps}}


def main(argv):
    home = Path(argv[0]).resolve()
    action = argv[1]
    data = home / 'work' if action == 'prepare' else home
    data.mkdir(parents=True, exist_ok=True)
    os.environ.update(MODELANVIL_HOME=str(data), DJANGO_SETTINGS_MODULE='modelanvil.settings', DATABASE_NAME='modelanvil.db',
                      MODELANVIL_UPDATE_CHECK='0', MODELANVIL_DESKTOP='0', MODELANVIL_OPENCODE='0', DJANGO_DEBUG='1')
    import django
    django.setup()
    if action == 'prepare':
        prepare(home)
    else:
        print('RESULT ' + json.dumps(run(home, *argv[2:4])))


if __name__ == '__main__':
    main(sys.argv[1:])
