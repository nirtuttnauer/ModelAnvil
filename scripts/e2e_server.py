"""Start a throwaway ModelAnvil API for the Playwright end-to-end suite.

Everything lives in a fresh state directory: its own SQLite database and artifact
root, the `bootstrap_dev` workspace, the live teamwork channel, and a fake OpenAI-compatible chat provider on
127.0.0.1 that the dev project is allowed to use. No GPU, torch or network needed.

    python scripts/e2e_server.py --port 8765
    python scripts/e2e_server.py --newcomer   # a practice workspace for watching a newcomer (docs/product/newcomer-sessions.md)

The Playwright config (web/playwright.config.ts) runs this as a web server.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
MANAGE = str(ROOT / 'manage.py')
E2E_BUILDS = str(ROOT / 'scripts' / 'e2e_builds.py')
E2E_MODELS = str(ROOT / 'scripts' / 'e2e_models.py')
# Two installed providers so the blind side-by-side comparison has two models.
PROVIDERS = {'echo': ('E2E echo provider', 'e2e-echo-1', 'Echo'), 'second': ('E2E second provider', 'e2e-second-1', 'Second')}


# A workspace of its own for model builds, so a build never shows up on the bootstrap workspace's screens.
BUILDS_KEY = 'mkv_e2e_builds_owner_key_1234567890'
# Another one with models that finished builds made (scripts/e2e_models.py).
MODELS_KEY = 'mkv_e2e_models_owner_key_1234567890'


OPENINGS = {
    'billing': ['My card was charged twice', 'The invoice shows the wrong amount', 'I still wait for my refund', 'Your receipt lists a plan I never chose',
                'Why did the monthly price go up', 'My discount is missing', 'I paid but it still says overdue', 'Please send me a new invoice'],
    'access': ['I cannot sign in', 'The reset link never arrives', 'My password stopped working', 'It says my account is locked',
               'The code from my phone is refused', 'I lost the phone I sign in with', 'A new colleague has no invitation', 'I am signed out every few minutes'],
    'technical': ['The app crashes when I open a report', 'Uploads stop at ninety percent', 'The page stays white', 'Search finds nothing at all',
                  'Export gives me an empty file', 'Notifications arrive hours late', 'The dashboard loads forever', 'Buttons do nothing on my tablet'],
}
# What a label that a person made up is probably about.
ABOUT = {'billing': 'pay|bill|invoice|money|price|refund|charge', 'access': 'access|account|log|sign|password|user'}
# Approved blind tests are kept out of every later build's training, so a suite that is run again needs many more messages than one build does.
CONTEXTS = ['since the update this morning', 'and my boss needs it before noon', 'even after restarting the laptop twice', 'while I am travelling in Spain',
            'which never happened last year', 'and nobody answered the chat yesterday', 'for the second time this week', 'on both Chrome and Safari',
            'right before our big launch', 'and I already tried everything in the help pages',
            'while the whole team is waiting', 'and the help page did not help', 'only on the office network', 'after I changed my address',
            'although it worked on Monday', 'during our weekly meeting', 'and I need an answer today', 'from my phone and my laptop',
            'whenever I use the long form', 'since we moved to a new building', 'with two different accounts', 'as soon as I press save',
            'on the first day of every month', 'while my colleague has no such problem', 'and a restart changed nothing', 'late in the evening',
            'for customers in another country', 'just after the trial ended', 'in the middle of a call', 'every time I come back from lunch']


def teacher_reply(messages):
    """What a teacher model says when a build asks it for examples (modelanvil/builds/teacher.py), or None for ordinary chat.

    It writes support messages for the label asked for, never the same one twice in a build, and its reviewers know the right label."""
    system, asked = str(messages[0].get('content')), str(messages[-1].get('content'))
    if 'You design diverse test data' in system:
        return json.dumps([{'name': 'tone', 'values': ['calm', 'in a hurry']}, {'name': 'length', 'values': ['short', 'long']}])
    if 'write the one message they send' in system:
        label = re.search(r'correct label is "([^"]+)"', asked)
        name = label.group(1) if label else ''
        n = teacher_reply.count = teacher_reply.count + 1
        openings = OPENINGS.get(name) or OPENINGS[next((pile for pile, words in ABOUT.items() if re.search(words, name.lower())), 'technical')]
        text = f'{openings[n % len(openings)]} {CONTEXTS[(n // len(openings)) % len(CONTEXTS)]}.'
        if name in OPENINGS:
            return text
        # A label a person made up: the number keeps two labels from getting the same message, and the reviewer looks it up.
        text = f'{text} My order is {1000 + n}.'
        teacher_reply.labels[text] = name
        return text
    if 'careful reviewer of training data' in system:
        label = next((label for text, label in teacher_reply.labels.items() if text in asked), None) or next(
            (label for label, openings in OPENINGS.items() if any(opening in asked for opening in openings)), 'pass')
        return f'LABEL: {label}\nREASON: It fits.'
    return None


teacher_reply.count, teacher_reply.labels = 0, {}


def label_reply(messages):
    """Suggests a label for a room (modelanvil/labeling/suggesting.py): billing words, then login words. With neither it says
    "1", which is another label when the labels come in the other order, so ModelAnvil sees that it is not sure."""
    system, asked = (next((m['content'] for m in messages if m['role'] == role), '') for role in ('system', 'user'))
    if system.startswith('You help a team write clear labeling rules'):
        return 'Anything about an invoice is Billing, even when the person cannot sign in.'
    if not system.startswith('You label items the way this team does'):
        return None
    names = [line.split('. ', 1)[1] for line in asked.split('Labels:\n')[1].split('\n\n')[0].splitlines()]
    item = asked.rsplit('Item: ', 1)[1].lower()
    found = next((name for name, words in (('Billing', ('charge', 'refund')), ('Login', ('password', 'sign in'))) if any(word in item for word in words)), None)
    return str(names.index(found) + 1 if found in names else 1)


def reply_for(model, messages):
    """Deterministic answer so tests and snapshots never depend on a real model."""
    if messages and (written := label_reply(messages)) is not None:
        return written
    if messages and (written := teacher_reply(messages)) is not None:
        return written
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
    parser.add_argument('--newcomer', action='store_true', help='also make an account with one live and one unclear model, and print how to sign in')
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
    builds = json.loads(manage('shell', '-c', (
        'import json; from modelanvil.identity.models import ApiKey, Project, Team, Tenant, hash_api_key; '
        'from modelanvil.runners.training.managed import training_allowance; '
        't = Tenant.objects.create(slug="e2e-builds", name="Builds workspace"); '
        'team = Team.all_objects.create(tenant_id=t.pk, name="Builds", slug="builds"); '
        'p = Project.all_objects.create(tenant_id=t.pk, team=team, name="Support tickets", slug="support-tickets"); '
        f'ApiKey.objects.create(tenant=t, name="Builds owner", role="owner", secret_hash=hash_api_key("{BUILDS_KEY}")); '
        'training_allowance(t.pk, allow_new=True); '
        'print(json.dumps({"tenant": str(t.pk), "project": str(p.pk)}))'), env=env, capture=True).strip().splitlines()[-1])
    subprocess.run([sys.executable, E2E_MODELS, MODELS_KEY], cwd=ROOT, env=env, check=True)
    endpoint = f'http://127.0.0.1:{provider.server_port}/v1/chat/completions'
    providers = {slug: {'name': name, 'endpoint': endpoint, 'model': upstream, 'credential_id': 'e2e'} for slug, (name, upstream, _) in PROVIDERS.items()}
    scopes = {key: (scope, providers), f'{builds["tenant"]}:{builds["project"]}': (builds, {'echo': {**providers['echo'], 'name': 'E2E teacher'}})}
    if options.newcomer:
        email, password = 'guest@example.com', f'practice-{secrets.token_hex(4)}'
        made = subprocess.run([sys.executable, E2E_MODELS, '--newcomer', email, password], cwd=ROOT, env=env, check=True, capture_output=True, text=True).stdout
        place = json.loads(made.strip().splitlines()[-1])
        scopes[f'{place["tenant"]}:{place["project"]}'] = (place, {'echo': {**providers['echo'], 'name': 'Practice teacher'}})
        # The trainer is a stand-in too, so the guide must not ask the guest to set up training on this computer.
        env['E2E_COMPUTER_READY'] = '1'
        print(f'Newcomer session: sign in with {email} and {password}', flush=True)
    env['MODELANVIL_EXTERNAL_PROVIDERS'] = json.dumps({name: installed for name, (_, installed) in scopes.items()})
    env['MODELANVIL_EXTERNAL_PROVIDER_KEYS'] = json.dumps({name: {'e2e': 'e2e-test-key'} for name in scopes})
    # Each project's privacy policy must opt in to the installed providers before chat can use them.
    for place, _ in scopes.values():
        manage('shell', '-c', (
            'from modelanvil.core.models import ProjectPrivacyPolicy; from modelanvil.runners import external_inference; '
            f'targets = [t["id"] for t in external_inference.installed_targets("{place["tenant"]}", "{place["project"]}")]; '
            f'ProjectPrivacyPolicy.all_objects.update_or_create(tenant_id="{place["tenant"]}", project_id="{place["project"]}", '
            'defaults={"external_generation_targets": targets})'), env=env)

    server = subprocess.Popen([sys.executable, E2E_BUILDS, 'runserver', f'127.0.0.1:{options.port}', '--noreload'], cwd=ROOT, env=env)
    # The live channel (presence, cursors, change events) shares the same database.
    live = subprocess.Popen([sys.executable, MANAGE, 'live_server', '--port', str(options.live_port or options.port + 2)], cwd=ROOT, env=env)
    # Model builds run for real except for the models and the trainer.
    builds = subprocess.Popen([sys.executable, E2E_BUILDS], cwd=ROOT, env=env)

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
