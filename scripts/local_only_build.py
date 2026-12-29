"""Run a complete build that stays on this computer while every outside connection is refused and written down.

It starts ModelAnvil the ordinary way (manage.py run_local: the server, the training service and the build runner, each its
own process) with a fresh data folder, starts a build with "this computer" as the teacher, waits until it is trained and
scored, serves the model and asks it one question. It fails, naming the address, if any of those processes or the ones they
start tried to reach anything outside this computer.

    python scripts/local_only_build.py --tiny                      a random tiny model on the CPU, about a minute
    python scripts/local_only_build.py --model-dir <folder>        the real build, on a computer that can train

The real build needs the base model's files, already downloaded, in <folder>. Both need requirements.gpu.txt.
--result writes a dated record with the version. tests/local_only/guard/sitecustomize.py says what is watched and how.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / 'tests' / 'local_only' / 'guard'
DESCRIPTION = 'Sort support tickets into billing, bugs and other'
#: Programs that only describe this computer (its hardware and installed libraries) or keep it from sleeping during a build.
#: Python itself runs `file` on its own program to name the platform.
LOCAL_TOOLS = {'caffeinate', 'systemd-inhibit', 'ldconfig', 'sysctl', 'system_profiler', 'nvidia-smi', 'rocm-smi', 'lscpu', 'uname', 'vm_stat', 'pmset', 'file'}


class Failed(Exception):
    pass


def attempts(log):
    """``(outside, unwatched, processes)`` from the guard's file."""
    lines = [json.loads(line) for line in Path(log).read_text(encoding='utf-8').splitlines()] if Path(log).exists() else []
    outside = [line for line in lines if line['kind'] == 'outside']
    unwatched = sorted({line['command'] for line in lines if line['kind'] == 'unwatched'
                        and Path(line['command'].split(' ')[0]).name not in LOCAL_TOOLS})
    return outside, unwatched, len({line['pid'] for line in lines if line['kind'] == 'watching'})


def judge(log, sent):
    """Raise Failed unless nothing left this computer: neither by the guard's file nor by the build's own record."""
    outside, unwatched, processes = attempts(log)
    if outside:
        named = sorted({f'{line["address"]} (by {line["program"]})' for line in outside})
        raise Failed('Tried to reach outside this computer: ' + '; '.join(named))
    if unwatched:
        raise Failed('Started programs that could not be watched: ' + '; '.join(unwatched))
    if processes < 4:  # run_local and its three services
        raise Failed(f'Only {processes} processes were watched, so this shows nothing.')
    if sent['state'] != 'nothing':
        raise Failed(f'The build recorded calls outside: {json.dumps(sent["calls"])}')
    return processes


class Client:
    def __init__(self, port, key):
        self.base = f'http://127.0.0.1:{port}/api/v1'
        self.headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'}

    def __call__(self, method, path, body=None):
        request = urllib.request.Request(self.base + path, method=method, headers=self.headers,
                                         data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=600) as response:
                return json.loads(response.read() or b'null')
        except urllib.error.HTTPError as exc:
            raise Failed(f'{method} {path} answered {exc.code}: {exc.read().decode(errors="replace")[:1000]}') from None


def wait(what, check, seconds, service):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if service.poll() is not None:
            raise Failed(f'ModelAnvil stopped while waiting for {what}.')
        try:
            found = check()
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            found = None
        if found:
            return found
        time.sleep(1)
    raise Failed(f'Timed out waiting for {what}.')


def build(call, service, *, seconds, examples):
    projects = wait('the server', lambda: call('GET', '/projects/'), 120, service)
    call.headers['X-Project-ID'] = str((projects['results'] if isinstance(projects, dict) else projects)[0]['id'])
    wait('the training service', lambda: call('GET', '/fine-tuning/options/')['compute']['available'], 300, service)
    call('POST', '/fine-tuning/setup/', {})  # registers the base model, which is also the only teacher here
    draft = call('POST', '/model-specs/draft/', {'description': DESCRIPTION})
    started = call('POST', '/model-builds/', {'spec': {**draft['spec'], 'examples': examples}, 'review': 'skip', 'teacher_model': 'this_computer'})
    path = f'/model-builds/{started["build_id"]}/'

    def finished():
        now = call('GET', path)
        if now['status'] in ('failed', 'cancelled'):
            raise Failed(f'The build {now["status"]} on {now["step"]}: {now["error"]}')
        return now if now['status'] == 'completed' else None
    done = wait('the build', finished, seconds, service)
    if not done['deployment']:
        done = call('POST', path + 'deploy/', {'outcome': done['verdict']})
    answer = call('POST', '/inference/chat/completions', {'model': done['deployment'], 'max_tokens': 8,
                                                          'messages': [{'role': 'user', 'content': 'I was charged twice this month'}]})
    if answer['choices'][0]['finish_reason'] not in ('stop', 'length'):
        raise Failed('The served model did not answer.')
    return done


def run(home, *, tiny, model_dir, device, seconds, examples):
    log = home / 'outside.jsonl'
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    # Nothing of the person's own settings, keys or proxies reaches the build under test.
    env = {key: value for key, value in os.environ.items() if not key.startswith(('MODELANVIL_', 'DATABASE_', 'DJANGO_', 'HF_'))
           and key.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    env.update(PYTHONPATH=str(GUARD), MODELANVIL_OUTSIDE_LOG=str(log), MODELANVIL_HOME=str(home), MODELANVIL_LOCAL_MODEL_DIR=str(model_dir),
               MODELANVIL_DEVICE_LOCK_ROOT=str(home / 'locks') if tiny else os.environ.get('MODELANVIL_DEVICE_LOCK_ROOT', ''),
               DJANGO_SETTINGS_MODULE='tests.local_only.settings' if tiny else 'modelanvil.settings', TOKENIZERS_PARALLELISM='false',
               **({'OMP_NUM_THREADS': '1'} if tiny else {}))
    env = {key: value for key, value in env.items() if value}
    manage = [sys.executable, str(ROOT / 'manage.py')]
    said = [subprocess.run([*manage, command], cwd=ROOT, env=env, check=True, stdout=subprocess.PIPE, text=True).stdout
            for command in ('migrate', 'bootstrap_dev')]
    key = re.search(r'API key active: (\S+)', said[-1]).group(1)
    with (home / 'service.log').open('w') as output:
        service = subprocess.Popen([*manage, 'run_local', f'127.0.0.1:{port}', '--device', device], cwd=ROOT, env=env,
                                   stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            done = build(Client(port, key), service, seconds=seconds, examples=examples)
        finally:
            if service.poll() is None:
                service.send_signal(signal.SIGINT)
                try:
                    service.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(service.pid, signal.SIGKILL)
                    service.wait()
    processes = judge(log, done['sent'])
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {'date': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'version': (ROOT / 'VERSION').read_text().strip(), 'commit': revision,
            'computer': f'{platform.system()} {platform.release()} {platform.machine()}', 'device': device,
            'model': 'tiny random model' if tiny else done['plan']['base_model']['name'],
            'steps': {step['id']: step['state'] for step in done['steps']}, 'verdict': done['verdict'], 'served_as': done['deployment'],
            'processes_watched': processes, 'outside_attempts': 0, 'sent': done['sent']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tiny', action='store_true')
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--device', default='mps:0')
    parser.add_argument('--examples', type=int, default=24)
    parser.add_argument('--hours', type=float, default=6)
    parser.add_argument('--result', type=Path, help='where to write the dated record')
    parser.add_argument('--keep', type=Path, help='a new folder for the data and logs, kept afterwards')
    args = parser.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so the services it started are stopped too
    if args.tiny == bool(args.model_dir):
        parser.error('Choose --tiny or --model-dir.')
    sys.path.insert(0, str(ROOT))
    if args.keep:
        args.keep.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix='modelanvil-local-only-') as temporary:
        home = (args.keep or Path(temporary)).resolve()
        model_dir = args.model_dir.resolve() if args.model_dir else home / 'tiny-model'
        if args.tiny:
            from tests.local_only.apps import make_model
            make_model(model_dir)
        try:
            result = run(home, tiny=args.tiny, model_dir=model_dir, device='cpu' if args.tiny else args.device,
                         seconds=300 if args.tiny else args.hours * 3600, examples=args.examples)
        except Failed as exc:
            print(f'FAILED: {exc}', file=sys.stderr)
            if (home / 'service.log').exists():
                print((home / 'service.log').read_text()[-4000:], file=sys.stderr)
            return 1
    text = json.dumps(result, indent=2)
    if args.result:
        args.result.write_text(text + '\n', encoding='utf-8')
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
