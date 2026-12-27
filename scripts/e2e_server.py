"""Start a throwaway ModelAnvil API for the Playwright end-to-end suite.

Everything lives in a fresh state directory: its own SQLite database and artifact
root, the `bootstrap_dev` workspace, the live teamwork channel, and a fake OpenAI-compatible chat provider on
127.0.0.1 that the dev project is allowed to use. No GPU, torch or network needed.

    python scripts/e2e_server.py --port 8765

The Playwright config (web/playwright.config.ts) runs this as a web server.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
MANAGE = str(ROOT / 'manage.py')
# Two installed providers so the blind side-by-side comparison has two models.
PROVIDERS = {'echo': ('E2E echo provider', 'e2e-echo-1', 'Echo'), 'second': ('E2E second provider', 'e2e-second-1', 'Second')}


def reply_for(model, messages):
    """Deterministic answer so tests and snapshots never depend on a real model."""
    last = next((m.get('content') for m in reversed(messages) if m.get('role') == 'user'), '')
    if isinstance(last, list):
        last = ' '.join(part.get('text', '') for part in last if isinstance(part, dict))
    prefix = next((label for _, upstream, label in PROVIDERS.values() if upstream == model), 'Echo')
    return f'{prefix}: {str(last).strip()[:200]}'


class ProviderHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if not self.path.endswith('/chat/completions'):
            self.send_response(404); self.end_headers(); return
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
        model = body.get('model') or ''
        text = reply_for(model, body.get('messages') or [])
        words = text.split(' ')
        usage = {'prompt_tokens': 8, 'completion_tokens': len(words), 'total_tokens': 8 + len(words)}
        if not body.get('stream'):
            payload = json.dumps({'id': 'e2e', 'object': 'chat.completion', 'model': model, 'usage': usage,
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text}, 'finish_reason': 'stop'}]}).encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload))); self.end_headers(); self.wfile.write(payload); return
        self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
        chunks = [{'choices': [{'index': 0, 'delta': {'content': word if i == 0 else ' ' + word}, 'finish_reason': None}]}
                  for i, word in enumerate(words)]
        chunks += [{'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]}, {'choices': [], 'usage': usage}]
        for chunk in chunks:
            chunk['model'] = model
            self.wfile.write(('data: ' + json.dumps(chunk) + '\n\n').encode()); self.wfile.flush()
        self.wfile.write(b'data: [DONE]\n\n'); self.wfile.flush()


def manage(*args, env, capture=False):
    result = subprocess.run([sys.executable, MANAGE, *args], cwd=ROOT, env=env, check=True,
                            capture_output=capture, text=True)
    return result.stdout if capture else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=int(os.environ.get('E2E_API_PORT', '8765')))
    parser.add_argument('--provider-port', type=int, default=0, help='defaults to --port + 1')
    parser.add_argument('--live-port', type=int, default=0, help='live teamwork channel; defaults to --port + 2')
    parser.add_argument('--state-dir', default=os.environ.get('E2E_STATE_DIR', ''))
    options = parser.parse_args()

    state = Path(options.state_dir or tempfile.mkdtemp(prefix='modelanvil-e2e-'))
    shutil.rmtree(state, ignore_errors=True)
    state.mkdir(parents=True)

    provider = ThreadingHTTPServer(('127.0.0.1', options.provider_port or options.port + 1), ProviderHandler)
    threading.Thread(target=provider.serve_forever, daemon=True).start()

    env = {**os.environ, 'DJANGO_DEBUG': '1', 'PYTHONUNBUFFERED': '1',
           'DATABASE_ENGINE': 'sqlite', 'DATABASE_NAME': str(state / 'e2e.sqlite3'),
           'MODELANVIL_ARTIFACT_ROOT': str(state / 'artifacts'),
           'MODELANVIL_DEVICE_LOCK_ROOT': str(state / 'device-locks'),
           'MODELANVIL_SELF_SERVICE_ACCOUNTS': '1',
           # Keep the About panel's update check off the network.
           'MODELANVIL_UPDATE_CHECK': '0',
           # Every test signs up from 127.0.0.1; the production limits would throttle the suite.
           'MODELANVIL_ACCOUNTS_THROTTLE': '1000/min', 'MODELANVIL_ANON_THROTTLE': '6000/min',
           'LOG_LEVEL': os.environ.get('LOG_LEVEL', 'WARNING')}
    manage('migrate', '--noinput', '-v', '0', env=env)
    manage('bootstrap_dev', env=env)
    scope = json.loads(manage('shell', '-c', (
        'import json; from modelanvil.identity.models import Project; '
        'p = Project.all_objects.order_by("created_at").first(); '
        'print(json.dumps({"tenant": str(p.tenant_id), "project": str(p.pk)}))'), env=env, capture=True).strip().splitlines()[-1])
    key = f'{scope["tenant"]}:{scope["project"]}'
    endpoint = f'http://127.0.0.1:{provider.server_port}/v1/chat/completions'
    env['MODELANVIL_EXTERNAL_PROVIDERS'] = json.dumps({key: {
        slug: {'name': name, 'endpoint': endpoint, 'model': upstream, 'credential_id': 'e2e'}
        for slug, (name, upstream, _) in PROVIDERS.items()}})
    env['MODELANVIL_EXTERNAL_PROVIDER_KEYS'] = json.dumps({key: {'e2e': 'e2e-test-key'}})
    # The project's privacy policy must opt in to the installed provider before chat can use it.
    manage('shell', '-c', (
        'from modelanvil.core.models import ProjectPrivacyPolicy; from modelanvil.runners import external_inference; '
        f'targets = [t["id"] for t in external_inference.installed_targets("{scope["tenant"]}", "{scope["project"]}")]; '
        f'ProjectPrivacyPolicy.all_objects.update_or_create(tenant_id="{scope["tenant"]}", project_id="{scope["project"]}", '
        'defaults={"external_generation_targets": targets})'), env=env)

    server = subprocess.Popen([sys.executable, MANAGE, 'runserver', f'127.0.0.1:{options.port}', '--noreload'], cwd=ROOT, env=env)
    # The live channel (presence, cursors, change events) shares the same database.
    live = subprocess.Popen([sys.executable, MANAGE, 'live_server', '--port', str(options.live_port or options.port + 2)], cwd=ROOT, env=env)
    # Model builds run for real except for the models and the trainer.
    builds = subprocess.Popen([sys.executable, str(ROOT / 'scripts' / 'e2e_builds.py')], cwd=ROOT, env=env)

    def stop(signum, frame):
        builds.terminate()
        live.terminate()
        server.terminate()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        code = server.wait()
    finally:
        builds.terminate()
        live.terminate()
        provider.shutdown()
        if not options.state_dir:
            shutil.rmtree(state, ignore_errors=True)
    time.sleep(0.1)
    sys.exit(code)


if __name__ == '__main__':
    main()
