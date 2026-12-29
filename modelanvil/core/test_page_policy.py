"""The rule for what a page may load and run, on the three servers that send the web app."""
import os
import re
import tempfile
from pathlib import Path
from unittest import mock

from django.test import SimpleTestCase, TestCase

from modelanvil import desktop
from modelanvil.core import page_policy

ROOT = Path(__file__).resolve().parents[2]


def rules(policy):
    return {name: values for name, *values in (part.split() for part in policy.split(';') if part.strip())}


class RuleTests(SimpleTestCase):
    def test_the_app_runs_only_its_own_script_files(self):
        app = rules(page_policy.APP)
        self.assertEqual(app['script-src'], ["'self'"])
        self.assertEqual((app['object-src'], app['base-uri'], app['frame-ancestors']), (["'none'"],) * 3)
        # Nothing may come from, or go to, another address.
        self.assertFalse(re.search(r'https?:|wss?:|\*', page_policy.APP))

    def test_the_page_for_previews_and_plugin_panels_is_cut_off(self):
        frame = rules(page_policy.FRAME)
        self.assertEqual(frame['sandbox'], ['allow-scripts'])
        self.assertEqual((frame['default-src'], frame['form-action']), (["'none'"], ["'none'"]))
        self.assertNotIn('connect-src', frame)
        self.assertEqual(frame['frame-ancestors'], ["'self'"])

    def test_both_caddyfiles_send_the_same_rule(self):
        for name in ('selfhost', 'production'):
            with self.subTest(name):
                text = (ROOT / 'deploy' / name / 'Caddyfile').read_text()
                sent = {where: dict(re.findall(r'^\t\t([\w-]+) "?(.*?)"?$', block, re.M))
                        for where, block in re.findall(r'^\theader (@\w+) \{\n(.*?)^\t\}', text, re.M | re.S)}
                self.assertIn(f'\t@app not path {page_policy.FRAME_PAGE}\n', text)
                self.assertIn(f'\t@frame path {page_policy.FRAME_PAGE}\n', text)
                # Older versions of Safari do not count wss: as the same address, so the live view's is named.
                live = "connect-src 'self' wss://{$MODELANVIL_DOMAIN}:{$MODELANVIL_HTTPS_PORT}"
                self.assertEqual(sent['@app']['Content-Security-Policy'].replace(live, "connect-src 'self'"), page_policy.APP)
                self.assertIn(live, sent['@app']['Content-Security-Policy'])
                self.assertEqual(sent['@frame']['Content-Security-Policy'], page_policy.FRAME)
                self.assertEqual((sent['@app']['X-Frame-Options'], sent['@frame']['X-Frame-Options']), ('DENY', 'SAMEORIGIN'))
                self.assertNotIn('Report-Only', text)


class DesktopServerTests(TestCase):
    def setUp(self):
        self.dist = Path(tempfile.mkdtemp())
        for name in ('index.html', 'frame.html'):
            (self.dist / name).write_text(name)
        with mock.patch.dict(os.environ, MODELANVIL_WEB_DIST=str(self.dist)):
            self.application = desktop.build_application()

    def get(self, path):
        from django.test import RequestFactory
        sent = {}

        def start(status, headers, *_):
            sent.update(status=status, headers=headers)
        answer = self.application(RequestFactory().get(path).environ, start)
        b''.join(answer)
        if hasattr(answer, 'close'):
            answer.close()
        return sent['status'], sent['headers']

    def test_every_answer_carries_the_rule_once(self):
        for path in ('/', '/api/v1/health/', '/no-such-page', page_policy.FRAME_PAGE):
            with self.subTest(path):
                _, headers = self.get(path)
                for name, value in page_policy.headers(path).items():
                    self.assertEqual([v for k, v in headers if k.lower() == name.lower()], [value])

    def test_a_rule_that_a_page_sets_for_itself_stays(self):
        def page(environ, start_response):
            start_response('200 OK', [('content-security-policy', "default-src 'none'")])
            return [b'']
        sent = []
        page_policy.protected(page)({'PATH_INFO': '/'}, lambda status, headers, *_: sent.extend(headers))
        self.assertEqual([v for k, v in sent if k.lower() == 'content-security-policy'], ["default-src 'none'"])
