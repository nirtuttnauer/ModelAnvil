"""A project's own OpenCode key against a stand-in for OpenCode's API."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
from unittest.mock import patch

from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.core.installation_secrets import PUBLIC_DEFAULTS
from modelanvil.core.models import AuditEvent, ProjectPrivacyPolicy
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners import external_inference, opencode_key
from modelanvil.runners.models import OpenCodeCredential

KEY = 'oc-test-0123456789-wxyz'


def model(name, **more):
    return {'id': name, 'name': name.title(), 'type': 'chat', 'open_weights': True, 'api': {'chat-completions': {}},
            'cost': {'text': {'input': {'price': 0.1}, 'output': {'price': 0.5}}},
            'capabilities': {'reasoning': {'supported': True, 'effort': ['low', 'high']}}, **more}


LIST = {'data': [model('deepseek-v4.1-flash'), model('kimi-k3', capabilities={}), model('closed-1', open_weights=False), model('embed-1', type='embedding'),
                 model('deepseek-v4.1-flash-free', cost={'text': {'input': {'price': 0}, 'output': {'price': 0}}}), model('other-api', api={'messages': {}}), 'odd']}


@override_settings(ALLOWED_HOSTS=['testserver'], MODELANVIL_OPENCODE=False, MODELANVIL_OFFLINE=False)
class OpenCodeKeyTests(TestCase):
    def setUp(self):
        self.seen, self.usage, self.chat, self.said = [], 200, 200, None
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def answer(self, status, body, kind='application/json', **headers):
                self.send_response(status); self.send_header('Content-Type', kind)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers(); self.wfile.write(body)

            def do_GET(self):
                owner.seen.append((self.path, dict(self.headers), None))
                if self.path.endswith('/usage'):
                    return self.answer(owner.usage, owner.said or json.dumps({'error': {'message': f'no {KEY}'}}).encode(), **({'Location': '/stolen'} if owner.usage == 302 else {}))
                self.answer(200, json.dumps(LIST).encode())

            def do_POST(self):
                owner.seen.append((self.path, dict(self.headers), json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                if owner.chat != 200:
                    return self.answer(owner.chat, KEY.encode())
                rows = [*[{'choices': [{'delta': {'reasoning_content': 'hm' * 100}}]}] * 4000, {'choices': [{'delta': {'content': 'billing'}}]},
                        {'choices': [{'delta': {}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 3, 'completion_tokens': 2, 'total_tokens': 9, 'cost': 0.1}}]
                self.answer(200, b''.join(b'data: ' + json.dumps(row).encode() + b'\n\n' for row in rows) + b'data: [DONE]\n\n', 'text/event-stream')

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close); self.addCleanup(server.shutdown)
        patcher = patch.object(opencode_key, 'BASE', f'http://127.0.0.1:{server.server_port}'); patcher.start(); self.addCleanup(patcher.stop)
        for listing in opencode_key._listed.values():
            listing.clear(); self.addCleanup(listing.clear)
        home = tempfile.TemporaryDirectory(); self.addCleanup(home.cleanup); self.home = Path(home.name)
        override = override_settings(MODELANVIL_HOME=self.home); override.enable(); self.addCleanup(override.disable)
        self.tenant = Tenant.objects.create(slug='ok', name='OK')
        self.team = Team.objects.create(tenant_id=self.tenant.pk, slug='team', name='Team')
        self.project, self.client = self.new_project('one', Role.ADMIN)
        self.addCleanup(reset_context)

    def new_project(self, slug, role):
        project = Project.objects.filter(slug=slug).first() or Project.objects.create(tenant_id=self.tenant.pk, team=self.team, slug=slug, name=slug)
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=project, name=f'{slug}-{role}', role=role, secret_hash=hashed)
        client = APIClient(); client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret)
        return project, client

    def save(self, key=KEY, client=None):
        return (client or self.client).post('/api/v1/opencode-connection/', {'api_key': key}, format='json')

    def targets(self, client=None):
        return (client or self.client).get('/api/v1/privacy/').json()['installed_generation_targets']

    def allow(self, target):
        saved = self.client.put('/api/v1/privacy/', {'offline': False, 'acquisition_origins': [], 'measurement_retention_days': 30,
                                                     'external_generation_targets': [target['id']]}, format='json')
        self.assertEqual(saved.status_code, 200, saved.content)

    def ask(self, target):
        return self.client.post('/api/v1/inference/chat/completions', {'model': target['id'], 'messages': [{'role': 'user', 'content': 'hello'}], 'max_tokens': 32}, format='json')

    def test_listed_unlisted_and_changed_models(self):
        """What is offered is what the service says is open or somebody reviewed, and a name alone claims nothing."""
        said = lambda name, value: {**model(name), 'open_weights': value}  # noqa: E731
        silent = {key: value for key, value in model('deepseek-v9').items() if key != 'open_weights'}
        closed = {key: value for key, value in model('gpt-9').items() if key != 'open_weights'}
        found = {m['id']: m['says_open'] for m in opencode_key.parse('opencode', {'data': [
            said('kimi-k3', True), said('kimi-k2.6', False), said('new-lab-1', True), said('qwen9-max', False), silent, closed]})}
        self.assertEqual(found, {'opencode/kimi-k3': True, 'opencode/kimi-k2.6': False, 'opencode/new-lab-1': True, 'opencode/deepseek-v9': None})
        terms = {name: opencode_key.model_terms.opencode(name, says_open=value) for name, value in found.items()}
        self.assertEqual({name: (row['reviewed'], row['open']) for name, row in terms.items()}, {
            'opencode/kimi-k3': (True, 'yes'), 'opencode/kimi-k2.6': (False, 'unknown'), 'opencode/new-lab-1': (False, 'unknown'),
            'opencode/deepseek-v9': (False, 'unknown')})
        self.assertTrue(terms['opencode/kimi-k2.6']['changed'])

    def test_a_saved_key_is_checked_encrypted_and_never_returned(self):
        saved = self.save(f'  {KEY}\n')
        self.assertEqual(saved.status_code, 201, saved.content)
        self.assertEqual((saved.json()['key_hint'], saved.json()['covers_go'], saved['Cache-Control']), ('wxyz', True, 'no-store'))
        path, headers, _ = self.seen[0]
        self.assertEqual((path, headers['Authorization'], headers['User-Agent']), ('/go/v1/usage', f'Bearer {KEY}', 'ModelAnvil'))
        row = OpenCodeCredential.all_objects.values().get()
        self.assertNotIn(KEY, repr(row))
        shown = [saved.content.decode(), self.client.get('/api/v1/opencode-connection/').content.decode(), json.dumps(self.targets()),
                 self.client.get('/api/v1/privacy/diagnostics/').content.decode(), repr(list(AuditEvent.all_objects.values()))]
        for text in shown:
            self.assertNotIn(KEY, text)

    def test_a_refused_key_is_not_saved_or_repeated(self):
        for usage, words in ((401, 'did not accept'), (500, 'HTTP 500'), (302, 'HTTP 302')):
            self.usage = usage
            refused = self.save()
            self.assertEqual(refused.status_code, 400)
            self.assertIn(words, refused.content.decode()); self.assertNotIn(KEY, refused.content.decode())
        self.assertNotIn('/stolen', [path for path, *_ in self.seen])
        before = len(self.seen)
        for text in ('two words here', 'short', 'x' * 501, f'{KEY}\nHost: elsewhere'):
            refused = self.save(text)
            self.assertEqual(refused.status_code, 400); self.assertNotIn(text, refused.content.decode())
        self.assertEqual(len(self.seen), before)
        self.assertFalse(OpenCodeCredential.all_objects.exists())

    def test_only_an_administrator_changes_it_and_each_project_has_its_own(self):
        _, viewer = self.new_project('one', Role.VIEWER)
        self.assertEqual(self.save(client=viewer).status_code, 403)
        self.save()
        self.assertEqual(viewer.delete('/api/v1/opencode-connection/').status_code, 403)
        other, client = self.new_project('two', Role.ADMIN)
        self.assertFalse(client.get('/api/v1/opencode-connection/').json()['saved'])
        self.assertEqual(self.targets(client), [])
        row = OpenCodeCredential.all_objects.get()
        row.project_id = other.pk  # the same sealed text, moved to another project, opens nothing
        self.assertIsNone(opencode_key._unseal(row))

    def test_the_key_brings_open_paid_models_that_answer_once_ticked(self):
        self.save()
        self.assertEqual([t['model'] for t in self.targets()], ['opencode/deepseek-v4.1-flash', 'opencode/kimi-k3', 'opencode-go/deepseek-v4.1-flash', 'opencode-go/kimi-k3'])
        self.assertTrue(all('Authorization' not in headers for path, headers, _ in self.seen if path.endswith('/models')))
        target = self.targets()[2]
        self.assertEqual(self.ask(target).status_code, 404)
        self.allow(target)
        answer = self.ask(target)
        self.assertEqual(answer.status_code, 200, answer.content)
        self.assertEqual(answer.json()['choices'][0]['message']['content'], 'billing')
        self.assertEqual(answer.json()['usage']['total_tokens'], 5)
        path, headers, body = self.seen[-1]
        self.assertEqual((path, headers['Authorization']), ('/go/openai/v1/chat/completions', f'Bearer {KEY}'))
        self.assertEqual((body['model'], body['reasoning_effort'], body['max_tokens']), ('deepseek-v4.1-flash', 'low', 32 + opencode_key.THINKING_TOKENS))
        self.assertNotIn('tools', body)

    def test_a_key_without_go_brings_pay_as_you_go_models_only(self):
        self.usage, self.said = 403, b'<html>Blocked</html>'
        self.assertIn('HTTP 403', self.save().content.decode())  # a firewall on the way says nothing about the key
        self.said = None
        self.assertFalse(self.save().json()['covers_go'])
        self.assertEqual({t['model'].split('/')[0] for t in self.targets()}, {'opencode'})

    def test_refusals_say_why_without_the_provider_words(self):
        self.save(); target = self.targets()[0]; self.allow(target)
        value = external_inference.resolve(target['id'], self.tenant.pk, self.project.pk)
        for status, words in ((401, 'Add it again'), (402, 'no balance'), (403, 'region'), (429, 'limit'), (500, 'HTTP 500'), (302, 'HTTP 302')):
            self.chat = status
            with self.assertRaises(ValueError) as caught, external_inference.session(value, [{'role': 'user', 'content': 'a'}], max_tokens=8,
                    temperature=0, seed=None, prompt_format='model', device='external') as stream:
                list(stream)
            self.assertIn(words, str(caught.exception)); self.assertNotIn(KEY, str(caught.exception))

    def test_removing_the_key_or_going_offline_stops_its_models(self):
        self.save(); target = self.targets()[0]; self.allow(target)
        ProjectPrivacyPolicy.all_objects.update(offline=True)
        self.assertEqual(self.targets(), [])
        self.assertEqual(self.save().status_code, 400)
        ProjectPrivacyPolicy.all_objects.update(offline=False)
        self.assertEqual(self.client.delete('/api/v1/opencode-connection/').json()['saved'], False)
        self.assertFalse(OpenCodeCredential.all_objects.exists())
        self.assertEqual(self.ask(target).status_code, 404)

    def test_the_operator_can_refuse_keys(self):
        self.save()
        with override_settings(MODELANVIL_OPENCODE_KEYS=False):
            self.assertEqual(self.save().status_code, 400)
            self.assertFalse(self.client.get('/api/v1/opencode-connection/').json()['allowed'])
            self.assertEqual(self.targets(), [])
            self.assertEqual(self.client.delete('/api/v1/opencode-connection/').status_code, 200)

    def test_a_changed_installation_secret_asks_for_the_key_again(self):
        with override_settings(MODELANVIL_SECRETS_KEY='first'):
            self.save()
        with override_settings(MODELANVIL_SECRETS_KEY='second'):
            self.assertTrue(self.client.get('/api/v1/opencode-connection/').json()['needs_key_again'])
            self.assertEqual(self.targets(), [])

    def test_a_key_is_never_saved_under_an_example_secret(self):
        for example in sorted(PUBLIC_DEFAULTS):
            for changed in ({'SECRET_KEY': example, 'MODELANVIL_SECRETS_KEY': ''}, {'MODELANVIL_SECRETS_KEY': example}):
                with self.subTest(changed=changed), override_settings(**changed):
                    with self.assertRaisesMessage(ValueError, 'example secret'):
                        opencode_key.save(self.tenant.pk, self.project.pk, KEY, covers_go=False, actor='')
        self.assertFalse(OpenCodeCredential.all_objects.exists())
