#!/usr/bin/env python3
"""Start the staged backend the way the desktop app does and check that it serves.

Uses desktop/build/backend/ from prepare_backend.py, or a checkout's interpreter
with --python and --app. Checks the web app, the signed-in API, and that the
backend exits when its stdin closes (which is how it follows the app's lifetime).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# Every list the web app's pages load. A 5xx usually means a file the backend
# reads at runtime is missing from APP_PATHS in prepare_backend.py.
PAGE_ENDPOINTS = '''
accounts/status/ alignment-runs/ alignment-runs/preference-artifacts/ artifacts/ audio/ audio/jobs/ audit/
budget-policies/ budget-policies/permissions/ budget-reservations/ build/ capability-ledger/ chat-comparisons/
chat-conversations/ context-recipe-versions/ dataset-bank/acquisitions/ dataset-bank/sources/ dataset-revisions/
datasets/ evaluation-runs/ evaluation-suite-versions/ fine-tuning/options/ health/ index-versions/ inference/models/
jobs/ knowledge-bases/ labeling-campaigns/ model-imports/ model-versions/ models/ recipes/ recipes/runs/
release-versions/ runner-manifests/ serving-endpoints/ specialists/ specialists/jobs/ tenants/ tokenizers/
training-runs/ usage-events/ usage-events/summary/ worker-inventory/ worker-inventory/queue-diagnosis/
worker-pools/ workers/setup/
'''.split()

BACKEND = Path(__file__).resolve().parents[1] / 'build' / 'backend'
READY_PREFIX = 'MODELANVIL_DESKTOP_READY '


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def get(url: str, token: str | None = None, project: str | None = None) -> tuple[int, str, bytes]:
    headers = {'Authorization': f'Bearer {token}'} if token else {}
    if project:
        headers['X-Project-ID'] = project
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
            return response.status, response.headers.get('Content-Type', ''), response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get('Content-Type', ''), error.read()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    default_python = BACKEND / 'python' / ('python.exe' if sys.platform == 'win32' else 'bin/python3')
    parser.add_argument('--python', type=Path, default=default_python)
    parser.add_argument('--app', type=Path, default=BACKEND / 'app')
    args = parser.parse_args()
    args.python, args.app = args.python.absolute(), args.app.resolve()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data_dir:
        process = subprocess.Popen(
            [str(args.python), '-s', '-m', 'modelanvil.desktop', '--data-dir', data_dir, '--port', str(free_port())],
            cwd=args.app, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            env={**os.environ, 'PYTHONPATH': str(args.app), 'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1'},
        )
        ready: dict = {}

        def read() -> None:
            for line in process.stdout:
                if line.startswith(READY_PREFIX):
                    ready.update(json.loads(line[len(READY_PREFIX):]))

        threading.Thread(target=read, daemon=True).start()
        try:
            check(process, ready)
            portability(args.python, args.app, data_dir)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


PORTABILITY_CHECK = '''
import os, django
django.setup()
from modelanvil.device_admission import DeviceBusy, device_lease, host_key
from modelanvil.runners.training.hardware import total_memory_bytes
assert total_memory_bytes() and total_memory_bytes() > 2**30, total_memory_bytes()
assert len(host_key()) == 64
with device_lease('cuda:0'):
    try:
        with device_lease('cuda:0'):
            raise SystemExit('A second lease on the same device was granted.')
    except DeviceBusy:
        pass
with device_lease('cuda:0'):
    pass  # Released by the first block.
print('ok')
'''


def portability(python: Path, app: Path, data_dir: str) -> None:
    """Device locks and memory detection, which training needs, work on this OS."""
    env = {**os.environ, 'PYTHONPATH': str(app), 'PYTHONNOUSERSITE': '1', 'DJANGO_SETTINGS_MODULE': 'modelanvil.settings',
           'MODELANVIL_HOME': data_dir, 'MODELANVIL_DEVICE_LOCK_ROOT': os.path.join(data_dir, 'device-locks')}
    result = subprocess.run([str(python), '-s', '-c', PORTABILITY_CHECK], cwd=app, env=env, capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().endswith('ok'), result.stdout + result.stderr
    print('Device locks and memory detection work on this OS.')


def check(process: subprocess.Popen, ready: dict) -> None:
    started = time.monotonic()
    while not ready:
        if process.poll() is not None:
            raise SystemExit(f'The backend exited with {process.returncode} before it was ready.')
        if time.monotonic() - started > 240:
            process.kill()
            raise SystemExit('The backend was not ready within 240 seconds.')
        time.sleep(0.5)
    print(f'Ready after {time.monotonic() - started:.1f} s at {ready["url"]}')

    status, content_type, body = get(ready['url'])
    assert status == 200 and 'text/html' in content_type and b'<div id="root">' in body, (status, content_type, body[:200])
    status, _, body = get(ready['url'] + 'api/v1/accounts/access/', ready['token'])
    assert status == 200 and json.loads(body)['role'] == 'owner', body
    status, _, body = get(ready['url'] + 'api/v1/projects/', ready['token'])
    projects = json.loads(body)['results']
    assert status == 200 and projects, body
    failures = []
    for endpoint in PAGE_ENDPOINTS:
        status, _, body = get(ready['url'] + 'api/v1/' + endpoint, ready['token'], projects[0]['id'])
        if status >= 500:
            failures.append(f'{endpoint} -> {status}')
    assert not failures, 'Server errors: ' + ', '.join(failures)
    print(f'Web app, signed-in API and {len(PAGE_ENDPOINTS)} page endpoints respond.')

    process.stdin.close()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        raise SystemExit('The backend kept running after its stdin closed.') from None
    print('The backend exits when the app closes its stdin.')


if __name__ == '__main__':
    main()
