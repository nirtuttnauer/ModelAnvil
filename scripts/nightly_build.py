"""Build a small model for real, from a description to a deployed model that answers, through the public API.

    python scripts/nightly_build.py                       # everything in a temporary folder, removed at the end
    python scripts/nightly_build.py --models ~/models     # keep the downloaded models for the next run
    python scripts/nightly_build.py --result night.json   # also write what happened as JSON

It starts ModelAnvil with a fresh database, downloads a small open teacher model, describes a ticket sorter, and
waits while the build writes examples, trains and scores. Then it asks the deployed model a question. Everything
runs on this computer's processor: no paid service and no key. It needs requirements.txt and
requirements.inference.txt, 8 GB of memory and about 8 GB of disk.

This checks that the journey works, never how good the model is. A build puts its model live only when it clearly
beats the base model. When it doesn't, this script puts it live itself, through the same API, and says so.

Exit code 0: the deployed model answered. 1: something failed, and the last line names the step.
"""
import argparse
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESCRIPTION = 'Sort customer support messages into billing, bugs and other'
QUESTION = 'I was charged twice for my plan this month. Can I get one payment back?'
EXAMPLES = 24
SEED = 7
TEACHER = {'repo_id': 'Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'filename': 'qwen2.5-1.5b-instruct-q4_k_m.gguf', 'license': 'apache-2.0'}


class StepFailed(Exception):
    pass


class Api:
    def __init__(self, base, key):
        self.base, self.headers = base, {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}

    def call(self, method, path, body=None, timeout=900):
        request = urllib.request.Request(f'{self.base}/api/v1/{path}', method=method, headers=self.headers,
                                         data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise StepFailed(f'{method} {path} answered {exc.code}: {exc.read(1500).decode(errors="replace")}') from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise StepFailed(f'{method} {path} did not answer: {exc}') from None


class MemoryWatch(threading.Thread):
    """The most memory this script and everything it started held at once, read from ``ps`` every two seconds."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0

    def run(self):
        while True:
            rows = [line.split() for line in subprocess.run(['ps', '-axo', 'pid=,ppid=,rss='], capture_output=True, text=True).stdout.splitlines()]
            family = {str(os.getpid())}
            while more := {pid for pid, parent, _ in rows if parent in family} - family:
                family |= more
            self.peak = max(self.peak, sum(int(rss) for pid, _, rss in rows if pid in family) * 1024)
            time.sleep(2)


class Night:
    def __init__(self, work, models, teacher_revision):
        self.work, self.models, self.teacher_revision = work, models, teacher_revision
        self.processes, self.steps, self.result = [], [], {}
        self.step = 'start'
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            self.port = sock.getsockname()[1]
        self.env = {**os.environ, 'MODELANVIL_HOME': str(work), 'MODELANVIL_ARTIFACT_ROOT': str(work / 'artifacts'),
                    'MODELANVIL_LOCAL_MODEL_DIR': str(models / 'smollm2-135m-instruct'), 'MODELANVIL_PUBLIC_MODEL_DOWNLOADS': '1',
                    'MODELANVIL_UPDATE_CHECK': '0', 'DATABASE_ENGINE': 'sqlite', 'DATABASE_NAME': 'nightly.db', 'DJANGO_DEBUG': '1',
                    'TOKENIZERS_PARALLELISM': 'false', 'PYTHONUNBUFFERED': '1'}

    # ------------------------------------------------------------- helpers

    def begin(self, step, title):
        self.step = step
        self.steps.append({'step': step, 'title': title, 'seconds': None, 'detail': ''})
        self.started = time.monotonic()
        print(f'\n== {title}', flush=True)

    def done(self, detail=''):
        self.steps[-1].update(seconds=round(time.monotonic() - self.started, 1), detail=detail)
        print(f'   done in {self.steps[-1]["seconds"]} s. {detail}', flush=True)

    def manage(self, *command):
        done = subprocess.run([sys.executable, 'manage.py', *command], cwd=ROOT, env=self.env, capture_output=True, text=True)
        if done.returncode:
            raise StepFailed(f'manage.py {command[0]} failed: {(done.stderr or done.stdout)[-1500:]}')
        return done.stdout

    def start(self, name, *command):
        log = (self.work / f'{name}.log').open('w')
        self.processes.append((name, subprocess.Popen([sys.executable, 'manage.py', *command], cwd=ROOT, env=self.env,
                                                      stdout=log, stderr=subprocess.STDOUT, start_new_session=True)))

    def wait(self, check, seconds, what):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            for name, process in self.processes:
                if process.poll() is not None:
                    log = (self.work / f'{name}.log').read_text(errors='replace').splitlines()
                    said = [line for line in log if 'Error' in line and not line.startswith('{')]
                    raise StepFailed(f'The {name} service stopped. {said[0] if said else ""}'.strip())
            if (value := check()) is not None:
                return value
            time.sleep(3)
        raise StepFailed(f'{what} took longer than {seconds // 60} minutes.')

    def stop(self):
        for _, process in self.processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for _, process in self.processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()

    # --------------------------------------------------------------- steps

    def run(self):
        self.begin('start', 'Start ModelAnvil with a fresh database')
        self.manage('migrate', '--no-input')
        key = self.manage('bootstrap_dev').split('Local dev API key active: ')[1].split()[0]
        self.start('app', 'run_local', f'127.0.0.1:{self.port}', '--device', 'cpu')
        self.api = Api(f'http://127.0.0.1:{self.port}', key)
        self.wait(self.healthy, 120, 'Starting the server')
        tenant = self.rows('tenants/')[0]['tenant_id']
        self.api.headers['X-Project-ID'] = str(self.rows('projects/')[0]['id'])
        pool = int(self.manage('setup_model_import', '--tenant-id', tenant).split('pool=')[1].split()[0])
        self.start('imports', 'setup_model_import', '--tenant-id', tenant, '--run')
        self.wait(lambda: self.api.call('POST', 'model-specs/draft/', {'description': DESCRIPTION})['compute']['available'] or None,
                  900, 'Preparing the training service')
        self.done('The training service is ready on the processor.')

        self.begin('teacher', 'Download the teacher model')
        teacher = self.teacher(pool)
        self.done(f'{TEACHER["repo_id"]} at {self.result["teacher_revision"][:12]}.')

        self.begin('describe', f'Describe the model: "{DESCRIPTION}"')
        drafted = self.api.call('POST', 'model-specs/draft/', {'description': DESCRIPTION})
        spec = {**drafted['spec'], 'examples': EXAMPLES}
        build = self.api.call('POST', 'model-builds/', {'spec': spec, 'review': 'skip', 'teacher_model': teacher, 'seed': SEED})
        self.done(f'Labels: {", ".join(spec["labels"])}. Trains {drafted["plan"]["base_model"]["name"]}.')

        build = self.follow(build['build_id'])
        name = self.deployed(build)

        self.begin('answer', 'Ask the deployed model')
        reply = self.api.call('POST', 'inference/chat/completions', {
            'model': name, 'messages': [{'role': 'user', 'content': QUESTION}], 'max_tokens': 32, 'temperature': 0})
        answer = (reply['choices'][0]['message'].get('content') or '').strip()
        if not answer:
            raise StepFailed('The deployed model returned an empty answer.')
        self.result.update(question=QUESTION, answer=answer)
        self.done(f'"{QUESTION}" -> "{answer}"')

    def healthy(self):
        try:
            return self.api.call('GET', 'health/', timeout=5)
        except StepFailed:
            return None

    def rows(self, path):
        value = self.api.call('GET', path)
        return value['results'] if isinstance(value, dict) else value

    def teacher(self, pool):
        revision = self.teacher_revision or self.api.call('GET', f'model-imports/card/?repo_id={TEACHER["repo_id"]}')['revision']
        self.result.update(teacher=TEACHER['repo_id'], teacher_revision=revision)
        item = self.api.call('POST', 'model-imports/', {
            'name': 'Nightly teacher', 'repo_id': TEACHER['repo_id'], 'revision': revision, 'format': 'gguf',
            'filename': TEACHER['filename'], 'pool': pool, 'accepted_license': TEACHER['license'], 'idempotency_key': 'nightly-teacher'})

        def imported():
            state = self.api.call('GET', f'model-imports/{item["import_id"]}/')
            if state['job_status'] in ('failed', 'cancelled'):
                raise StepFailed(f'The teacher download {state["job_status"]}.')
            return state['candidate_id']
        return self.wait(imported, 1200, 'Downloading the teacher')

    def follow(self, build_id):
        """Watch the build. Each of its own steps becomes a step here, so a failure names the right one."""
        current = None

        def finished():
            nonlocal current
            build = self.api.call('GET', f'model-builds/{build_id}/')
            for item in build['steps']:
                if item['state'] in ('running', 'done', 'skipped', 'failed') and item['id'] not in [s['step'] for s in self.steps]:
                    if current:
                        self.done(current['note'])
                    self.begin(item['id'], item['title'])
                if self.steps[-1]['step'] == item['id']:
                    current = item
            if build['status'] in ('failed', 'cancelled'):
                self.keep_examples(build)
                raise StepFailed(build['error'] or f'The build was {build["status"]}.')
            return build if build['status'] == 'completed' else None
        build = self.wait(finished, 3600, 'The build')
        self.done(current['note'])
        self.keep_examples(build)
        return build

    def keep_examples(self, build):
        self.result.update(build_name=build['name'], examples_written=build['written'], examples_kept=build['kept'], evaluation=build['evaluation'],
                           examples=[{k: e.get(k) for k in ('input', 'target', 'status', 'split')} for e in build['examples']])

    def deployed(self, build):
        if build['deployment']:
            self.result['deployed_by'] = 'build'
            return build['deployment']
        # The verdict is about quality, which this run doesn't check. The trained model still has to be able to go live.
        self.begin('deploy_api', 'Put the trained model live')
        self.api.call('POST', 'deployments/', {'name': build['name'], 'model_version': build['result']['trained_model']})
        self.result['deployed_by'] = 'script'
        self.done('The build kept it back because it was not clearly better, so this script put it live.')
        return build['name']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--models', type=Path, help='folder that keeps the downloaded base model between runs')
    parser.add_argument('--teacher-revision', help='commit of the teacher repository; its newest one by default')
    parser.add_argument('--result', type=Path, help='write the outcome of every step to this JSON file')
    parser.add_argument('--logs', type=Path, help='copy the service logs here before cleaning up')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so a stopped run cleans up too
    memory, began = MemoryWatch(), time.monotonic()
    memory.start()
    work = Path(tempfile.mkdtemp(prefix='modelanvil-nightly-'))
    night = Night(work, (args.models or work / 'models').resolve(), args.teacher_revision)
    error = 'It was stopped before it finished.'
    try:
        night.run()
        error = ''
    except StepFailed as exc:
        error = str(exc)
    finally:
        night.stop()
        if error:
            for name, _ in night.processes:
                print(f'\n-- last lines of {name}.log\n' + '\n'.join((work / f'{name}.log').read_text(errors='replace').splitlines()[-40:]))
        if args.logs:
            args.logs.mkdir(parents=True, exist_ok=True)
            for log in work.glob('*.log'):
                shutil.copy(log, args.logs)
        shutil.rmtree(work, ignore_errors=True)
        outcome = {'status': 'failed' if error else 'passed', 'step': night.step, 'error': error,
                   'minutes': round((time.monotonic() - began) / 60, 1), 'peak_memory_gb': round(memory.peak / 1e9, 1),
                   'machine': f'{platform.system()} {platform.machine()}, {os.cpu_count()} processors', 'steps': night.steps, **night.result}
        if args.result:
            args.result.write_text(json.dumps(outcome, indent=2, ensure_ascii=False) + '\n')
    if error:
        print(f'\nFailed at "{night.step}": {error}')
        return 1
    print(f'\nPassed in {outcome["minutes"]} minutes, {outcome["peak_memory_gb"]} GB of memory at most.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
