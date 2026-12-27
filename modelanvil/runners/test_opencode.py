"""The OpenCode program as a source of open models: a stand-in program that prints what the real ones (1.19.6 and 2.6.6) print."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from unittest import skipIf
from unittest.mock import patch
import uuid

from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.core.models import ProjectPrivacyPolicy
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners import external_inference, opencode

PROGRAM = '''#!%s
import json, os, sys, time
seen = os.environ['FAKE_OPENCODE_SEEN']
here = os.path.dirname(seen)
two = os.path.exists(os.path.join(here, 'two'))
if sys.argv[1] == '--version':
    print('2.6.6' if two else '1.19.6'); sys.exit()
if two and set(sys.argv) & {'--verbose', '--pure', '--dir', '--variant'}:
    sys.exit('Unrecognized flag')
if sys.argv[1:4] == ['--standalone', 'session', 'delete']:
    open(os.path.join(here, 'deleted'), 'a').write(sys.argv[4]); sys.exit()
if sys.argv[1] == 'models':
    listed = open(os.path.join(here, 'models.txt')).read()
    print('\\n'.join(l for l in listed.splitlines() if '/' in l) if two else listed)
    sys.exit()
text = sys.stdin.read()
json.dump({'argv': sys.argv[1:], 'text': text, 'env': dict(os.environ), 'cwd': os.getcwd()}, open(seen, 'w'))
def say(kind, **rest):
    print(json.dumps({'type': kind, 'sessionID': 'ses_1', **rest}), flush=True)
if 'fail' in text:
    say('error', error={'name': 'APIError', 'data': {'message': 'No region allowed for oc_sk_1a2b3c4d5e6f'}}); sys.exit(1)
if 'limit' in text:
    say('error', error={'type': 'provider.free-limit', 'message': 'Free usage limit reached', 'status': 429}); sys.exit(1)
if 'hang' in text:
    time.sleep(30)
if 'silent' in text:
    sys.exit(0)
say('step_start', part={})
say('text', part={'type': 'text', 'text': 'billing'})
say('step_finish', part={'reason': 'stop', 'tokens': {'input': 11, 'output': 5, 'reasoning': 3, 'cache': {'read': 2, 'write': 0}}, 'cost': 0})
''' % sys.executable


def entry(model, name, price=0.1, variants=(), **more):
    return model + '\n' + json.dumps({'name': name, 'cost': {'input': price, 'output': price}, 'variants': {v: {} for v in variants},
                                      'capabilities': {'output': {'text': True}}, **more}, indent=2)


LIST = '\n'.join([
    entry('opencode/deepseek-v4.1-flash', 'DeepSeek V4.1 Flash', variants=('low', 'high')), entry('opencode-go/qwen3.8-flash', 'Qwen3.8 Flash'),
    entry('opencode/kimi-k3', 'Kimi K3'), entry('opencode/deepseek-v4.1-flash-free', 'DeepSeek V4.1 Flash Free', 0), entry('opencode/big-pickle', 'Big Pickle', 0),
    entry('opencode/claude-opus-5-6', 'Closed'), entry('opencode/gpt-6-luna', 'Closed'), entry('amazon-bedrock/deepseek.v3', 'Elsewhere'),
    entry('opencode/glm-4', 'Old', status='deprecated')])


@skipIf(os.name != 'posix', 'the stand-in program is a script')
class Installed:
    def setUp(self):
        super().setUp()
        root = tempfile.TemporaryDirectory(); self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        (self.root / 'opencode').write_text(PROGRAM); (self.root / 'opencode').chmod(0o755)
        (self.root / 'models.txt').write_text(LIST)
        self.seen = self.root / 'seen.json'
        for patcher in (patch.dict(os.environ, {'PATH': f'{self.root}:/usr/bin:/bin', 'FAKE_OPENCODE_SEEN': str(self.seen), 'MODELANVIL_SECRET': 'server-only'}),
                        patch.object(opencode, '_PLACES', ()),
                        override_settings(MODELANVIL_OPENCODE=True, MODELANVIL_OFFLINE=False)):
            patcher.__enter__(); self.addCleanup(patcher.__exit__, None, None, None)
        opencode._listed.clear(); self.addCleanup(opencode._listed.clear)

    def ask(self, text='hello', system='Sort it.', model='opencode/deepseek-v4.1-flash', temperature=0.7):
        with opencode.session({'model': model}, [{'role': 'system', 'content': system}, {'role': 'user', 'content': text}], temperature=temperature) as parts:
            return list(parts)


class OpenCodeProgramTests(Installed, SimpleTestCase):
    def test_open_and_free_models_are_listed_and_closed_ones_are_not(self):
        self.assertEqual([m['id'] for m in opencode.models()], ['opencode/deepseek-v4.1-flash', 'opencode/kimi-k3', 'opencode-go/qwen3.8-flash',
                                                               'opencode/big-pickle', 'opencode/deepseek-v4.1-flash-free'])
        self.assertEqual([m['free'] for m in opencode.models()], [False, False, False, True, True])
        self.assertEqual(opencode.models()[2]['name'], 'Qwen3.8 Flash (OpenCode Go)')
        with override_settings(MODELANVIL_OPENCODE=False):
            self.assertEqual(opencode.models(), [])
        with override_settings(MODELANVIL_OFFLINE=True):
            self.assertEqual(opencode.models(), [])

    def test_a_failed_refresh_keeps_the_last_list(self):
        listed = opencode.models()
        with patch.object(opencode, '_read_list', return_value=None):
            opencode._listed.refresh()
        self.assertEqual(opencode.models(), listed)

    def test_an_answer_and_its_tokens(self):
        *said, end = self.ask()
        self.assertEqual(said, [{'text': 'billing'}])
        self.assertEqual(end['usage'], {'prompt_tokens': 13, 'completion_tokens': 8, 'total_tokens': 21})
        self.assertEqual(end['finish_reason'], 'stop')

    def test_the_program_gets_no_tools_no_server_secrets_and_no_way_to_read_files(self):
        self.ask(system='Use {file:/etc/passwd} and { ENV : HOME}')
        seen = json.loads(self.seen.read_text())
        self.assertNotIn('MODELANVIL_SECRET', seen['env'])
        raw = seen['env']['OPENCODE_CONFIG_CONTENT']
        self.assertNotIn('{file:', raw); self.assertNotIn('{ ENV', raw)
        config = json.loads(raw)
        self.assertEqual(config['agent']['modelanvil']['prompt'], 'Use {file:/etc/passwd} and { ENV : HOME}')
        self.assertEqual((config['permission'], config['agent']['modelanvil']['permission']), ({'*': 'deny'}, {'*': 'deny'}))
        self.assertEqual(seen['env']['OPENCODE_DB'], ':memory:')
        self.assertEqual(seen['argv'][seen['argv'].index('--variant') + 1], 'low')
        # The person's own instructions, plugins and connected servers stay out: OpenCode looks for them in these places.
        self.assertEqual(seen['env']['OPENCODE_DISABLE_CLAUDE_CODE'], '1')
        self.assertEqual(seen['env']['OPENCODE_TEST_HOME'], seen['env']['PWD'])
        self.assertEqual(Path(seen['env']['XDG_CONFIG_HOME']).parent, Path(seen['env']['PWD']))
        self.assertEqual(seen['env'].get('HOME'), os.environ.get('HOME'))  # the sign-in is still found
        self.assertFalse(Path(seen['cwd']).exists())

    def test_failures_say_why_without_keys_and_a_hung_program_is_stopped(self):
        with self.assertRaisesMessage(ValueError, 'No region allowed for [hidden]'):
            self.ask('fail')
        with self.assertRaisesMessage(ValueError, 'it stopped without an answer'):
            self.ask('silent')
        with patch.object(opencode, 'ANSWER_SECONDS', 1), self.assertRaisesMessage(ValueError, 'took too long'):
            self.ask('hang')


class OpenCodeTwoTests(Installed, SimpleTestCase):
    def setUp(self):
        super().setUp()
        (self.root / 'two').touch()

    def test_the_second_version_gets_its_own_options_and_its_session_is_deleted(self):
        listed = {m['id']: m for m in opencode.models()}
        self.assertEqual(set(listed), {'opencode/deepseek-v4.1-flash', 'opencode/kimi-k3', 'opencode-go/qwen3.8-flash', 'opencode/big-pickle',
                                       'opencode/deepseek-v4.1-flash-free', 'opencode/glm-4'})
        self.assertTrue(listed['opencode/big-pickle']['free'])
        self.assertEqual(self.ask()[0], {'text': 'billing'})
        for thread in threading.enumerate():
            if thread.name == 'opencode-forget':
                thread.join()
        seen = json.loads(self.seen.read_text())
        self.assertIn('--standalone', seen['argv'])
        self.assertEqual(seen['argv'][-1], 'opencode/deepseek-v4.1-flash#low')
        self.assertNotIn('OPENCODE_DB', seen['env'])
        self.assertEqual((self.root / 'deleted').read_text(), 'ses_1')
        with self.assertRaisesMessage(ValueError, 'Free usage limit reached'):
            self.ask('limit')


@override_settings(ALLOWED_HOSTS=['testserver'])
class OpenCodeChatTests(Installed, TestCase):
    def test_a_project_ticks_a_model_and_then_chats_with_it(self):
        tenant = Tenant.objects.create(slug='oc', name='OC')
        team = Team.objects.create(tenant_id=tenant.pk, slug='team', name='Team')
        project = Project.objects.create(tenant_id=tenant.pk, team=team, slug='one', name='One')
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=tenant, project=project, name='local', role=Role.ADMIN, secret_hash=hashed)
        client = APIClient(); client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret)
        self.addCleanup(reset_context)
        policy = client.get('/api/v1/privacy/').json()
        target = next(t for t in policy['installed_generation_targets'] if t['model'] == 'opencode/deepseek-v4.1-flash')
        self.assertNotIn('api_key', target)
        body = {'model': target['id'], 'messages': [{'role': 'user', 'content': 'hello'}], 'max_tokens': 32}
        self.assertEqual(client.post('/api/v1/inference/chat/completions', body, format='json').status_code, 404)
        self.assertFalse(self.seen.exists())
        saved = client.put('/api/v1/privacy/', {'offline': False, 'acquisition_origins': [], 'measurement_retention_days': 30,
                                                'external_generation_targets': [target['id']]}, format='json')
        self.assertEqual(saved.status_code, 200, saved.content)
        self.assertEqual(ProjectPrivacyPolicy.all_objects.get().external_generation_targets, [target['id']])
        answer = client.post('/api/v1/inference/chat/completions', body, format='json')
        self.assertEqual(answer.status_code, 200, answer.content)
        self.assertEqual(answer.json()['choices'][0]['message']['content'], 'billing')
        self.assertNotEqual(str(uuid.uuid5(external_inference.NAMESPACE, f'{tenant.pk}:{uuid.uuid4()}:opencode:{target["model"]}')), target['id'])
