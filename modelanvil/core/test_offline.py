"""Offline mode opens no connection, and every module that can reach the internet is in the published table."""
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid
from unittest.mock import patch
from urllib.request import Request

from django.conf import settings
from django.test import SimpleTestCase, TestCase, override_settings

from modelanvil.core.privacy import PrivacyRefused, open_acquisition, refuse_when_offline

POLICY = Path(settings.BASE_DIR) / 'docs/engineering/private-data-policy.md'
NETWORK = re.compile(r'^\s*(?:import|from) (?:urllib\.request|http\.client|requests|httpx|huggingface_hub|smtplib|boto3|ftplib)\b'
                     r'|\bsend_mail\(|socket\.create_connection\(|(?:-m\', \'pip\')|[\'"](?:ssh|scp|rsync)[\'"], ?[\'"]-', re.M)


class OfflineTests(TestCase):
    def outside_calls(self):
        """Each way out that has no permission screen of its own. Chat, builds, publishing, search and rented computers have their own tests."""
        from modelanvil import desktop_runtime, version
        from modelanvil.agent_access import client_metadata, safe_http
        from modelanvil.rag import benchmark_expanded, decoder, embedding_model
        from modelanvil.runners import opencode, opencode_key
        yield 'model and dataset downloads', lambda: open_acquisition(Request('https://huggingface.co/a'), timeout=1)
        yield 'connected tool servers', lambda: safe_http.request('GET', 'https://tools.example/mcp')
        yield 'app sign-in documents', lambda: client_metadata.fetch('https://app.example/client.json')
        yield 'embedding model', embedding_model.cache_pinned_model
        yield 'retrieval answer model', decoder.cache_decoder
        yield 'benchmark labels', benchmark_expanded.cache_beir_qrels
        yield 'training runtime', desktop_runtime.start_install
        yield 'update check', lambda: self.assertEqual(version.update_status(force=True)['reason'], 'offline')
        yield 'OpenCode program', lambda: self.assertFalse(opencode.enabled())
        yield 'OpenCode models', lambda: self.assertEqual(opencode_key.models(uuid.uuid4(), uuid.uuid4()), (None, []))

    @override_settings(MODELANVIL_OFFLINE=True, MODELANVIL_OPENCODE=True, MODELANVIL_OPENCODE_KEYS=True)
    def test_an_offline_installation_opens_no_connection(self):
        with patch('socket.socket.connect') as connect, patch('socket.getaddrinfo') as resolve, patch('subprocess.Popen') as process:
            for name, call in self.outside_calls():
                with self.subTest(name):
                    try:
                        call()
                    except AssertionError:
                        raise
                    except Exception as error:  # noqa: BLE001 - each area has its own error type; all must say why
                        self.assertIn('offline', str(error))
            connect.assert_not_called()
            resolve.assert_not_called()
            process.assert_not_called()

    def test_the_refusal_says_which_setting_stopped_it(self):
        with override_settings(MODELANVIL_OFFLINE=True), self.assertRaisesMessage(PrivacyRefused, 'MODELANVIL_OFFLINE=1'):
            refuse_when_offline('The download')
        refuse_when_offline('The download')

    def test_downloads_run_as_plain_functions_still_honour_it(self):
        code = 'from modelanvil.core.privacy import refuse_when_offline; refuse_when_offline("The download")'
        env = {key: value for key, value in os.environ.items() if key not in ('DJANGO_SETTINGS_MODULE', 'MODELANVIL_OFFLINE')}
        for value, code_expected in (('0', 0), ('1', 1)):
            done = subprocess.run([sys.executable, '-c', code], env={**env, 'MODELANVIL_OFFLINE': value},
                                  cwd=settings.BASE_DIR, capture_output=True, text=True)
            self.assertEqual(done.returncode, code_expected, done.stderr)
        self.assertIn('MODELANVIL_OFFLINE=1', done.stderr)


class OutsideConnectionTableTests(SimpleTestCase):
    def test_every_module_that_can_open_a_connection_is_in_the_policy_page(self):
        page = POLICY.read_text()
        root = Path(settings.BASE_DIR)
        found = [path.relative_to(root).as_posix() for path in (root / 'modelanvil').rglob('*.py')
                 if not path.name.startswith('test') and '/tests/' not in path.as_posix() and NETWORK.search(path.read_text())]
        self.assertGreater(len(found), 15)
        self.assertEqual([name for name in found if name not in page], [],
                         'Add the module to the table of outside connections in docs/engineering/private-data-policy.md: '
                         'what it sends, when, who receives it and how to stop it.')

    def test_every_row_and_section_names_code_that_exists(self):
        page = POLICY.read_text()
        rows = [[cell.strip() for cell in line.strip().strip('|').split('|')] for line in page.splitlines() if line.startswith('| **')]
        self.assertGreater(len(rows), 15)
        for row in rows:
            self.assertEqual(len([cell for cell in row if cell]), 5, row[0])
        code = re.compile(r'`((?:modelanvil|desktop|web|scripts)/[\w/.-]+)`')
        self.assertEqual([path for path in sorted(set(code.findall(page))) if not (Path(settings.BASE_DIR) / path).exists()], [])
        for section in re.split(r'^## ', page, flags=re.M)[1:]:
            title = section.splitlines()[0]
            self.assertTrue(code.search(section) or re.search(r'`MODELANVIL_\w+', section), f'"{title}" names no code or setting.')
