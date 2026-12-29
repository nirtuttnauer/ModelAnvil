"""No installation runs on, or saves a credential under, a secret published in this repository."""
import io
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.core.exceptions import ImproperlyConfigured
from django.core.management import call_command
from django.test import SimpleTestCase, TestCase, override_settings

from modelanvil.agent_access import secret_box
from modelanvil.core import checks, installation_secrets, sealing
from modelanvil.core.installation_secrets import PUBLIC_DEFAULTS, django_secret, load_secret_files, read_or_create
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import Project, Team, Tenant
from modelanvil.runners import hub_accounts, opencode_key
from modelanvil.runners.models import HubCredential, OpenCodeCredential

ROOT = Path(__file__).resolve().parents[2]
SECRET_NAME = r'[A-Za-z0-9_]*(?:SECRET|PASSWORD|PASS|KEY|TOKEN)(?:_ACCESS_KEY|_ACCESS_KEY_ID|_KEY)?'
#: Setup files whose values an installation could end up running with.
SETUP_FILES = ('compose*.y*ml', 'deploy/**/*compose*.y*ml', 'deploy/**/.env.example', 'deploy/**/values.y*ml',
               '.github/workflows/*.y*ml', 'Dockerfile*', 'deploy/**/Dockerfile*')


def published_defaults(root=ROOT):
    """``{value: file}`` for every secret written out in a setup file or given as a default in the settings."""
    found = {}
    for pattern in SETUP_FILES:
        for path in root.glob(pattern):
            text = path.read_text()
            values = re.findall(rf'\$\{{{SECRET_NAME}:-([^}}]+)\}}', text)
            for match in re.finditer(rf'^\s*(?:-\s+|ENV\s+)?{SECRET_NAME}\s*[:=][ \t]*(\S[^\n]*?)\s*$', text, re.M):
                values.append(match[1].strip('\'"'))
            values += re.findall(r'(?:amqp|postgres(?:ql)?)://[^:/\s]+:([^@$\s]+)@', text)
            for value in values:
                # Filled in from elsewhere, or an instruction in place of a value.
                if value.startswith(('$', '/', '#', '&', '*', '{')) or 'secrets.' in value or value.startswith('replace-with-') or value in ('""', "''"):
                    continue
                found[value] = path.relative_to(root).as_posix()
    for path in (root / 'modelanvil/settings.py', root / 'modelanvil/production.py'):
        for value in re.findall(rf'''environ\.get\(\s*['"]{SECRET_NAME}['"],\s*['"]([^'"]+)['"]''', path.read_text()):
            found[value] = path.relative_to(root).as_posix()
    return found


class PublishedDefaultsTests(SimpleTestCase):
    def settings_process(self, module, **changes):
        env = {'PATH': os.environ.get('PATH', ''), 'PYTHONPATH': str(ROOT), 'MODELANVIL_HOME': self.home, 'DJANGO_SETTINGS_MODULE': module, **changes}
        return subprocess.run([sys.executable, '-c', 'import django; django.setup(); print("started")'],
                              cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)

    def setUp(self):
        home = tempfile.TemporaryDirectory(); self.addCleanup(home.cleanup); self.home = home.name

    def test_every_secret_in_a_setup_file_is_on_the_list(self):
        found = published_defaults()
        self.assertTrue(found, 'the search finds the throwaway passwords of the CI services')
        missing = {value: path for value, path in found.items() if value not in PUBLIC_DEFAULTS}
        self.assertFalse(missing, 'Add these published values to PUBLIC_DEFAULTS in modelanvil/core/installation_secrets.py, '
                                  'or leave them empty in the file.')

    def test_the_search_notices_a_new_default(self):
        root = Path(self.home)
        (root / 'modelanvil').mkdir()
        (root / 'modelanvil/settings.py').write_text("X = os.environ.get('DJANGO_SECRET_KEY', 'from-settings')")
        (root / 'modelanvil/production.py').write_text('')
        (root / 'compose.yaml').write_text('a:\n  DJANGO_SECRET_KEY: ${DJANGO_SECRET_KEY:-from-default}\n  DB_PASSWORD: written-out\n'
                                           '  URL: amqp://user:in-a-url@host\n  OTHER_SECRET: ${OTHER_SECRET:?set it}\n')
        self.assertEqual(set(published_defaults(root)), {'from-settings', 'from-default', 'written-out', 'in-a-url'})

    def test_installs_are_not_offered_a_working_default(self):
        """Only throwaway test services may have a written password."""
        for value, path in published_defaults().items():
            self.assertIn(path, ('.github/workflows/ci.yml', 'compose.premerge.yaml', 'compose.isolated-eval.yaml'), value)

    def test_all_three_readers_refuse_every_published_value(self):
        for value in sorted(PUBLIC_DEFAULTS):
            with self.subTest(value=value):
                for debug in (True, False):
                    with self.assertRaisesMessage(ImproperlyConfigured, 'DJANGO_SECRET_KEY'):
                        django_secret({'DJANGO_SECRET_KEY': value}, home=Path(self.home), debug=debug, command='runserver')
                with override_settings(SECRET_KEY=value, MODELANVIL_SECRETS_KEY='', DEBUG=True):
                    self.assertEqual([error.id for error in checks.check_secrets_are_private(None)], ['modelanvil.E001'])
                    with self.assertRaises(ValueError):
                        sealing.seal(sealing.OPENCODE_KEY, 'example', ('tenant', 'project'))
                    with self.assertRaises(ValueError):
                        hub_accounts.encrypt_token('hf_example')
                    with self.assertRaises(ValueError):
                        secret_box.seal({'token': 'example'})

    def test_startup_stops_and_says_what_to_do(self):
        example = 'local-only-change-before-deploy'
        for module, env in (('modelanvil.settings', {'DJANGO_SECRET_KEY': example}), ('modelanvil.settings', {'DJANGO_SECRET_KEY': example, 'DJANGO_DEBUG': '0'}),
                            ('modelanvil.settings', {'MODELANVIL_SECRETS_KEY': example}), ('modelanvil.production', {'DJANGO_SECRET_KEY': example})):
            with self.subTest(module=module, env=env):
                result = self.settings_process(module, **env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('token_urlsafe', result.stderr); self.assertIn('replace_example_secret', result.stderr)
        strong = 'a1b2c3d4e5f6g7h8i9j0' * 3
        production = {'DJANGO_SECRET_KEY': strong, 'DJANGO_ALLOWED_HOSTS': 'localhost', 'MODELANVIL_PUBLIC_ORIGIN': 'https://localhost', 'DATABASE_ENGINE': 'postgresql',
                      'DATABASE_NAME': 'm', 'DATABASE_USER': 'm', 'DATABASE_HOST': 'db'}
        result = self.settings_process('modelanvil.production', **production, DATABASE_PASSWORD='local-dev-only')
        self.assertNotEqual(result.returncode, 0); self.assertIn('DATABASE_PASSWORD', result.stderr)
        self.assertEqual(self.settings_process('modelanvil.production', **production, DATABASE_PASSWORD='one-of-its-own').returncode, 0)

    def test_a_local_install_makes_one_private_secret_and_keeps_it(self):
        path = Path(self.home) / 'secret-key'
        self.assertEqual(self.settings_process('modelanvil.settings').returncode, 0)
        first = path.read_text()
        self.assertGreaterEqual(len(first), 50)
        if os.name == 'posix':
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(self.settings_process('modelanvil.settings').returncode, 0)
        self.assertEqual(path.read_text(), first)

    def test_building_an_image_writes_no_secret_into_it(self):
        for command in ('check', 'collectstatic'):
            self.assertTrue(django_secret({}, home=Path(self.home), debug=True, command=command))
        self.assertEqual(list(Path(self.home).iterdir()), [])

    def test_a_server_without_a_secret_does_not_start(self):
        with self.assertRaisesMessage(ImproperlyConfigured, 'DJANGO_SECRET_KEY is required'):
            django_secret({}, home=Path(self.home), debug=False, command='runserver')

    def test_secret_files(self):
        path = Path(self.home) / 'password'; path.write_text('from-a-file\n')
        env = {'DATABASE_PASSWORD_FILE': str(path), 'DJANGO_SECRET_KEY_FILE': str(path), 'DJANGO_SECRET_KEY': 'set directly'}
        load_secret_files(env, ('DATABASE_PASSWORD', 'DJANGO_SECRET_KEY', 'RABBITMQ_URL'))
        self.assertEqual((env['DATABASE_PASSWORD'], env['DJANGO_SECRET_KEY']), ('from-a-file', 'set directly'))
        self.assertNotIn('RABBITMQ_URL', env)
        path.write_text('')
        for broken in (path, Path(self.home) / 'missing'):
            with self.assertRaisesMessage(ImproperlyConfigured, 'DATABASE_PASSWORD_FILE'):
                load_secret_files({'DATABASE_PASSWORD_FILE': str(broken)}, ('DATABASE_PASSWORD',))


class ReplaceExampleSecretTests(TestCase):
    """An install that ran on an example secret keeps its connections."""

    def setUp(self):
        home = tempfile.TemporaryDirectory(); self.addCleanup(home.cleanup); self.home = Path(home.name)
        changed = override_settings(MODELANVIL_HOME=self.home, SECRET_KEY='s' * 50, MODELANVIL_SECRETS_KEY='')
        changed.enable(); self.addCleanup(changed.disable)
        self.addCleanup(reset_context)
        tenant = Tenant.objects.create(name='One', slug='one')
        team = Team.all_objects.create(tenant_id=tenant.pk, name='Team', slug='team')
        self.project = Project.all_objects.create(tenant_id=tenant.pk, team=team, name='One', slug='one')
        self.scope = {'tenant_id': tenant.pk, 'project': self.project}

    def run_command(self, **options):
        out = io.StringIO(); call_command('replace_example_secret', stdout=out, **options)
        return out.getvalue()

    def hub(self, material):
        return HubCredential.all_objects.create(**self.scope, token_ciphertext=sealing._box(sealing.HUB_ACCOUNT, (), material).encrypt(b'hf_saved').decode())

    def test_connections_sealed_with_an_example_secret_are_kept(self):
        from modelanvil.agent_access.models import RemoteMcpServer
        hub = self.hub('local-only-change-before-deploy')
        key = OpenCodeCredential.all_objects.create(**self.scope, key_ciphertext=sealing._box(sealing.OPENCODE_KEY, (str(self.scope['tenant_id']), str(self.project.pk)), 'random-of-its-own').encrypt(b'oc-saved').decode())
        (self.home / 'storage').mkdir(); (self.home / 'storage/opencode-sealing-key').write_text('random-of-its-own')
        server = RemoteMcpServer.objects.create(tenant_id=self.scope['tenant_id'], project_id=self.project.pk, name='Tools', endpoint='https://tools.example/mcp',
            sealed=sealing._box(sealing.TOOL_SERVER, (), 'insecure-development-key-change-me-in-production').encrypt(b'{"header_value":"saved"}').decode())
        self.assertIn('would be', self.run_command(dry_run=True))
        hub.refresh_from_db(); self.assertIsNone(hub_accounts.decrypt_token(hub.token_ciphertext))
        said = self.run_command()
        for row in (hub, key, server):
            row.refresh_from_db()
        self.assertEqual(hub_accounts.decrypt_token(hub.token_ciphertext), 'hf_saved')
        self.assertEqual(opencode_key._unseal(key), 'oc-saved')
        self.assertEqual(secret_box.unseal(server.sealed), {'header_value': 'saved'})
        self.assertIn('replace them at the service', said)
        for private in ('hf_saved', 'oc-saved', 'random-of-its-own'):
            self.assertNotIn(private, said)
        self.assertIn('already use', self.run_command())

    def test_a_connection_that_cannot_be_read_is_reported_and_left_alone(self):
        row = self.hub('some-other-private-secret'); before = row.token_ciphertext
        self.assertIn('could not be read', self.run_command())
        row.refresh_from_db(); self.assertEqual(row.token_ciphertext, before)


class SecretFileTests(SimpleTestCase):
    def test_an_empty_secret_file_is_an_error(self):
        with tempfile.TemporaryDirectory() as home, patch.object(installation_secrets.time, 'sleep'):
            path = Path(home) / 'secret-key'; path.write_text('')
            with self.assertRaisesMessage(ValueError, 'empty'):
                read_or_create(path)

