"""Changing the key for saved connections: nothing is lost, nothing leaks, and stopping halfway is safe."""
import base64
import hashlib
import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from django.core.management import CommandError, call_command
from django.test import SimpleTestCase, TestCase, override_settings

from modelanvil import desktop_backups
from modelanvil.agent_access import secret_box
from modelanvil.agent_access.models import RemoteMcpServer
from modelanvil.compute import remote_gpu_control
from modelanvil.compute.models import HomeComputer
from modelanvil.core import change_key, installation_keys, sealing
from modelanvil.core.models import AuditEvent
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.jobs.models import Worker, WorkerPool
from modelanvil.runners import hub_accounts, opencode_key, passport
from modelanvil.runners.models import HubCredential, OpenCodeCredential

MAIN = 'the-main-secret-of-this-test-installation-0123456789'
VALUES = ('hf_saved_token', 'oc-saved-key', 'tool-server-secret', 'home-token', 'weekly-master')


def sealed_before(kind, material, text, scope=()):
    """What versions before the shared module stored, worked out here on its own so a changed derivation fails."""
    if kind == 'hub':
        key = hashlib.sha256(b'modelanvil.hub-credential.v1:' + material.encode()).digest()
    elif kind == 'opencode':
        key = hashlib.sha256(':'.join(('modelanvil.opencode-key.v1', *map(str, scope), material)).encode()).digest()
    else:
        key = HKDF(algorithm=hashes.SHA256(), length=32, salt=b'modelanvil-remote-mcp', info=b'remote-mcp-credentials-v1').derive(material.encode())
    return Fernet(base64.urlsafe_b64encode(key)).encrypt(text.encode()).decode()


class KeyCase(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        (self.home / 'secret-key').write_text(MAIN)
        self.keys = self.home / 'installation-keys'
        self.use(MODELANVIL_HOME=self.home, MODELANVIL_KEYS_FILE=self.keys, SECRET_KEY=MAIN, MODELANVIL_SECRETS_KEY='', MODELANVIL_OLD_SECRETS_KEYS=[],
                 MODELANVIL_PASSPORT_SIGNING_KEY='', MODELANVIL_OLD_PASSPORT_SIGNING_KEY='', MODELANVIL_CHECKPOINT_SIGNING_KEY='', MODELANVIL_DESKTOP=True)
        self.addCleanup(reset_context)
        pause = patch.object(change_key.time, 'sleep'); pause.start(); self.addCleanup(pause.stop)
        self.tenant = Tenant.objects.create(name='One', slug='one')
        team = Team.all_objects.create(tenant_id=self.tenant.pk, name='T', slug='t')
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=team, name='P', slug='p')

    def use(self, **settings):
        changed = override_settings(**settings); changed.enable(); self.addCleanup(changed.disable)

    def connect(self, material=MAIN):
        """One saved value of each kind, as earlier versions stored them."""
        scope = {'tenant_id': self.tenant.pk, 'project': self.project}
        self.hub = HubCredential.all_objects.create(**scope, username='sample', token_ciphertext=sealed_before('hub', material, VALUES[0]))
        self.opencode = OpenCodeCredential.all_objects.create(**scope, key_ciphertext=sealed_before('opencode', material, VALUES[1], (self.tenant.pk, self.project.pk)))
        self.server = RemoteMcpServer.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, name='Tools', endpoint='https://tools.example/mcp',
                                                     sealed=sealed_before('box', material, json.dumps({'header_value': VALUES[2]})))
        pool = WorkerPool.all_objects.create(tenant_id=self.tenant.pk, name='home')
        worker = Worker.all_objects.create(tenant_id=self.tenant.pk, pool=pool, name='home')
        self.computer = HomeComputer.all_objects.create(tenant_id=self.tenant.pk, name='Study', helper_id='h', client_id='c', address='10.0.0.2', port=1,
                                                        fingerprint='f', worker=worker, sealed_token=sealed_before('box', material, json.dumps({'token': VALUES[3]})))
        state = self.home / 'backups' / 'state.json'; state.parent.mkdir(exist_ok=True)
        state.write_text(json.dumps({'folder': '/drive', 'sealed_key': sealed_before('box', material, json.dumps({'key': VALUES[4]}))}))

    def open(self):
        for row in (self.hub, self.opencode, self.server, self.computer):
            row.refresh_from_db()
        return (hub_accounts.decrypt_token(self.hub.token_ciphertext), opencode_key._unseal(self.opencode), secret_box.unseal(self.server.sealed)['header_value'],
                secret_box.unseal(self.computer.sealed_token)['token'], secret_box.unseal(desktop_backups.sealed_key())['key'])

    def sealed(self):
        self.open()
        return {self.hub.token_ciphertext, self.opencode.key_ciphertext, self.server.sealed, self.computer.sealed_token, desktop_backups.sealed_key()}

    def run_command(self, *flags):
        out = io.StringIO()
        with patch('sys.stderr', out):
            call_command('change_secrets_key', *flags, stdout=out)
        return out.getvalue()

    def assertPrivate(self, text):
        keys = installation_keys.read()
        for private in (*VALUES, MAIN, (self.home / 'secret-key').read_text(), *self.sealed(), *(keys.get(name, '-') for name in installation_keys.TEXTS)):
            self.assertNotIn(private, text)


class SealingTests(KeyCase):
    def test_values_saved_by_earlier_versions_open(self):
        self.connect()
        self.assertEqual(self.open(), VALUES)

    def test_old_new_wrong_and_missing_keys(self):
        old, new = 'old-key-' * 6, 'new-key-' * 6
        token = sealed_before('hub', old, 'value')
        for name, settings, found in (
                ('old key is current', {'MODELANVIL_SECRETS_KEY': old}, 'value'),
                ('old key in the list', {'MODELANVIL_SECRETS_KEY': new, 'MODELANVIL_OLD_SECRETS_KEYS': ['something-else', old]}, 'value'),
                ('old key was the main secret', {'MODELANVIL_SECRETS_KEY': new, 'SECRET_KEY': old}, 'value'),
                ('only wrong keys', {'MODELANVIL_SECRETS_KEY': new, 'MODELANVIL_OLD_SECRETS_KEYS': ['something-else']}, None),
                ('no old key', {'MODELANVIL_SECRETS_KEY': new}, None)):
            with self.subTest(name), override_settings(**settings):
                self.assertEqual(hub_accounts.decrypt_token(token), found)
                fresh = hub_accounts.encrypt_token('later')
                with override_settings(MODELANVIL_OLD_SECRETS_KEYS=[], SECRET_KEY=MAIN):
                    self.assertEqual(hub_accounts.decrypt_token(fresh), 'later')  # sealed with the current key, never an old one

    def test_one_kind_of_value_never_opens_as_another(self):
        token = sealing.seal(sealing.OPENCODE_KEY, 'x', ('tenant', 'project'))
        self.assertEqual(sealing.unseal(sealing.OPENCODE_KEY, token, ('tenant', 'project')), 'x')
        for purpose, scope in ((sealing.OPENCODE_KEY, ('tenant', 'other')), (sealing.HUB_ACCOUNT, ()), (sealing.TOOL_SERVER, ())):
            self.assertIsNone(sealing.unseal(purpose, token, scope))


class ChangeTests(KeyCase):
    def test_every_connection_moves_and_the_old_key_opens_nothing(self):
        self.connect()
        signer, before = passport.issuer_key(), self.sealed()
        checkpoint = remote_gpu_control.checkpoint_private_key()
        said = self.run_command()
        self.assertPrivate(said)
        self.assertEqual(said.count('Moved: '), 5)
        for name in ('"sample"', '"Tools"', '"Study"', '5 moved', 'Restart ModelAnvil now'):
            self.assertIn(name, said)
        self.assertFalse(self.sealed() & before)
        new_main = (self.home / 'secret-key').read_text()
        self.assertNotEqual(new_main, MAIN)
        self.assertEqual(installation_keys.read().get('earlier'), None)
        for main in (MAIN, new_main):  # programs that still run, and after the restart
            with override_settings(SECRET_KEY=main):
                self.assertEqual(self.open(), VALUES)
                self.assertEqual((passport.issuer_key(), remote_gpu_control.checkpoint_private_key()), (signer, checkpoint))
        with override_settings(SECRET_KEY=MAIN, MODELANVIL_KEYS_FILE=None):  # someone with a copy of the old secret
            self.assertIsNone(hub_accounts.decrypt_token(self.hub.token_ciphertext))
        self.assertEqual(oct(self.keys.stat().st_mode & 0o777), '0o600')

    def test_a_dry_run_changes_nothing(self):
        self.connect(); before = self.sealed()
        said = self.run_command('--dry-run')
        self.assertIn('5 would move', said); self.assertPrivate(said)
        self.assertEqual((self.sealed(), self.keys.exists(), (self.home / 'secret-key').read_text()), (before, False, MAIN))

    def test_stopping_at_any_point_and_running_again_finishes_with_one_new_key(self):
        class Killed(BaseException):
            pass

        def stopping_at(step, calls, real):
            def call(*args, **kwargs):
                calls.append(1)
                if len(calls) == step:
                    raise Killed
                return real(*args, **kwargs)
            return call
        for step in range(1, 9):
            with self.subTest(step=step):
                for model in (HubCredential, OpenCodeCredential, HomeComputer):
                    model.all_objects.all().delete()
                RemoteMcpServer.objects.all().delete(); Worker.all_objects.all().delete(); WorkerPool.all_objects.all().delete()
                self.keys.unlink(missing_ok=True); (self.home / 'secret-key').write_text(MAIN); self.connect()
                calls = []
                # Eight things are written: the keys, five values, the keys without the old one, and the main secret.
                with self.assertRaises(Killed), patch.object(sealing, 'seal', stopping_at(step, calls, sealing.seal)), \
                        patch.object(installation_keys, 'write_private', stopping_at(step, calls, installation_keys.write_private)):
                    change_key.change()
                self.assertEqual(self.open(), VALUES)
                begun = installation_keys.read().get('connections')
                self.assertTrue(change_key.change().finished)
                self.assertEqual(self.open(), VALUES)
                if 1 < step < 8:
                    self.assertEqual(installation_keys.read()['connections'], begun)
                self.assertNotEqual((self.home / 'secret-key').read_text(), MAIN)

    def test_a_value_that_no_key_opens_is_named_and_left_alone(self):
        self.connect()
        HubCredential.all_objects.update(token_ciphertext=sealed_before('hub', 'lost-key', 'x')); lost = HubCredential.all_objects.get().token_ciphertext
        said = self.run_command()
        self.assertIn('Failed', said); self.assertIn('4 moved, 0 already on the current key, 1 failed', said)
        self.assertEqual(HubCredential.all_objects.get().token_ciphertext, lost)

    def test_a_connection_from_an_example_secret_says_what_to_run(self):
        self.connect()
        example = sorted(change_key.PUBLIC_DEFAULTS)[0]
        HubCredential.all_objects.update(token_ciphertext=sealed_before('hub', example, VALUES[0]))
        for flags in (['--dry-run'], []):
            said = self.run_command(*flags)
            self.assertIn('Failed for now: still saved under an old example secret: Hugging Face account', said)
            self.assertIn('manage.py replace_example_secret', said); self.assertNotIn('Connect it again', said); self.assertNotIn(example, said)
        call_command('replace_example_secret', stdout=io.StringIO())
        self.assertEqual(self.open(), VALUES)
        self.assertNotIn('replace_example_secret', self.run_command())

    def test_a_connection_saved_meanwhile_keeps_its_newer_value(self):
        self.connect()
        real, done = sealing.seal, []

        def seal(purpose, text, scope=()):
            if purpose == sealing.HUB_ACCOUNT and not done:  # a person connects again between reading and writing
                done.append(1); HubCredential.all_objects.update(token_ciphertext=sealed_before('hub', MAIN, 'hf_newer'))
            return real(purpose, text, scope)
        with patch.object(sealing, 'seal', seal):
            report = change_key.change()
        self.assertTrue(report.finished); self.assertEqual(report.count('moved'), 5)
        self.assertEqual(self.open()[0], 'hf_newer')
        with override_settings(SECRET_KEY='x' * 50):
            self.assertEqual(self.open()[0], 'hf_newer')

    def test_a_value_that_stays_busy_keeps_the_old_key_until_the_next_run(self):
        self.connect()
        with patch.object(desktop_backups, 'replace_sealed_key', return_value=False), self.assertRaisesMessage(CommandError, 'Run the same command again'):
            self.run_command()
        self.assertTrue(change_key.under_way()); self.assertEqual((self.home / 'secret-key').read_text(), MAIN)
        self.assertEqual(self.open(), VALUES)
        self.assertIn('Restart ModelAnvil now', self.run_command()); self.assertFalse(change_key.under_way())

    def test_two_changes_and_a_backup_never_overlap(self):
        with change_key.alone(), self.assertRaisesMessage(CommandError, 'A backup or another key change is running'):
            self.run_command()
        self.assertFalse(self.keys.exists())

    def test_where_the_operator_holds_the_keys(self):
        self.connect(); self.keys.unlink(missing_ok=True)
        self.use(MODELANVIL_KEYS_FILE=None)
        self.assertIn('MODELANVIL_OLD_SECRETS_KEYS', self.run_command())  # says which steps are the operator's
        with override_settings(MODELANVIL_SECRETS_KEY='n' * 50, MODELANVIL_OLD_SECRETS_KEYS=[MAIN], SECRET_KEY='m' * 50):
            report = json.loads(self.run_command('--json'))
            self.assertEqual((report['moved'], report['finished'], report['restart'], report['own_keys']), (5, True, False, False))
        with override_settings(MODELANVIL_SECRETS_KEY='n' * 50, SECRET_KEY='m' * 50):
            self.assertEqual(self.open(), VALUES)
        self.assertFalse(self.keys.exists())

    def test_a_damaged_keys_file_stops_instead_of_sealing_with_another_key(self):
        self.keys.write_text('{"connections": 5}')
        with self.assertRaises(installation_keys.KeysUnreadable):
            hub_accounts.encrypt_token('x')


class PassportIdentityTests(KeyCase):
    def test_a_new_identity_is_recorded_once_for_each_workspace(self):
        other = Tenant.objects.create(name='Two', slug='two')
        before = passport.issuer_key()['key_id']
        said = self.run_command('--new-passport-identity')
        after = passport.issuer_key()['key_id']
        self.assertNotEqual(before, after); self.assertIn(before, said); self.assertIn(after, said)
        events = AuditEvent.all_objects.filter(action='passport.identity_change')
        self.assertEqual({(event.tenant_id, event.input_snapshot['from'], event.input_snapshot['to']) for event in events},
                         {(tenant.pk, before, after) for tenant in (self.tenant, other)})
        self.assertIsNotNone(passport.identity_ended(before, self.tenant.pk)); self.assertIsNone(passport.identity_ended(after, self.tenant.pk))

    def test_an_operator_changes_the_passport_key_in_the_settings(self):
        old, new = (base64.b64encode(bytes([number]) * 32).decode() for number in (1, 2))
        with override_settings(MODELANVIL_PASSPORT_SIGNING_KEY=new, MODELANVIL_OLD_PASSPORT_SIGNING_KEY=old, MODELANVIL_KEYS_FILE=None):
            for _ in range(2):
                self.run_command()
            self.assertEqual(AuditEvent.all_objects.get(resource_type='passport_identity').input_snapshot,
                             {'from': passport.key_id_of(old), 'to': passport.key_id_of(new)})
            with self.assertRaisesMessage(CommandError, 'MODELANVIL_PASSPORT_SIGNING_KEY'):
                self.run_command('--new-passport-identity')


@override_settings(ALLOWED_HOSTS=['testserver'])
class DesktopKeyTests(KeyCase):
    URL = '/api/v1/desktop/key/'

    def headers(self, role=Role.OWNER, **extra):
        secret, digest = generate_api_key(); ApiKey.objects.create(tenant=self.tenant, name=role, role=role, secret_hash=digest, **extra)
        return {'HTTP_AUTHORIZATION': f'Bearer {secret}'}

    def post(self, headers=None, **body):
        return self.client.post(self.URL, json.dumps(body), content_type='application/json', **(headers or self.headers()))

    def test_an_owner_changes_the_key_and_sees_each_connection(self):
        self.connect()
        found = self.client.get(self.URL, **self.headers()).json()
        self.assertEqual((found['can_change'], found['under_way'], found['restart_needed'], len(found['connections'])), (True, False, False, 5))
        changed = self.post(action='change', new_passport_identity=True)
        self.assertEqual(changed.status_code, 200, changed.content)
        self.assertEqual((changed.json()['moved'], changed.json()['restart']), (5, True)); self.assertPrivate(changed.content.decode())
        self.assertTrue(self.client.get(self.URL, **self.headers()).json()['restart_needed'])
        self.assertEqual(self.open(), VALUES)
        event = AuditEvent.all_objects.get(resource_type='installation_key')
        self.assertEqual(event.input_snapshot, {'finished': True, 'moved': 5, 'failed': 0, 'new_passport_identity': True})
        self.assertNotEqual(AuditEvent.all_objects.get(resource_type='passport_identity').actor_kind, 'system')
        self.assertEqual(self.post(action='restart').status_code, 202)
        self.assertEqual(json.loads((self.home / 'backups/request.json').read_text())['action'], 'restart')

    def test_who_and_where(self):
        for role in (Role.ADMIN, Role.ENGINEER, Role.VIEWER):
            self.assertEqual(self.client.get(self.URL, **self.headers(role)).status_code, 403)
            self.assertEqual(self.post(self.headers(role), action='change').status_code, 403)
        self.assertEqual(self.post(self.headers(project=self.project), action='change').status_code, 403)
        self.assertEqual(self.post(action='something').status_code, 400)
        with change_key.alone():
            self.assertEqual(self.post(action='change').status_code, 409)
        with override_settings(MODELANVIL_DESKTOP=False):
            self.assertEqual(self.client.get(self.URL, **self.headers()).status_code, 404)
        with override_settings(MODELANVIL_SECRETS_KEY='o' * 50):
            self.assertEqual(self.post(action='change').status_code, 400)
        self.assertFalse(self.keys.exists())


class KeysFileTests(SimpleTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup); self.home = Path(folder.name)

    def test_only_a_new_installation_gets_a_key_of_its_own(self):
        installation_keys.prepare(self.home)
        first = installation_keys.read(self.home / 'installation-keys')
        self.assertGreaterEqual(len(first['connections']), 50)
        installation_keys.prepare(self.home)
        self.assertEqual(installation_keys.read(self.home / 'installation-keys'), first)
        for existing in ('secret-key', 'modelanvil.db'):
            home = self.home / existing.replace('.', '-'); home.mkdir(); (home / existing).write_text('x')
            installation_keys.prepare(home)
            self.assertFalse((home / 'installation-keys').exists())

    def test_the_file_counts_where_modelanvil_made_the_secret(self):
        self.assertIsNone(installation_keys.locate(self.home, 'from-the-operator'))
        (self.home / 'secret-key').write_text('made-here')
        self.assertIsNone(installation_keys.locate(self.home, 'from-the-operator'))
        self.assertEqual(installation_keys.locate(self.home, 'made-here'), self.home / 'installation-keys')
        self.assertIsNone(installation_keys.locate(self.home, 'made-here', command='test'))
        # Once it exists, this folder's connections are sealed with it, whatever the main secret is.
        installation_keys.write({'connections': 'k'}, self.home / 'installation-keys')
        self.assertEqual(installation_keys.locate(self.home, 'changed'), self.home / 'installation-keys')
