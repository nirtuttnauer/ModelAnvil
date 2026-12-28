"""One version for every package, the update check, and the release helpers."""
from __future__ import annotations

import importlib.util
import io
import subprocess
import tempfile
from pathlib import Path
from unittest import mock

from django.core.management import call_command
from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil import version
from modelanvil.core.tenancy import set_active_tenant
from modelanvil.identity.models import ApiKey, Role, Tenant, generate_api_key

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('release_version_script', ROOT / 'scripts' / 'version.py')
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


def feed(tag, **extra):
    def fetch(url, timeout):
        fetch.calls.append(url)
        return {'tag_name': tag, 'html_url': f'https://example.invalid/{tag}', 'body': 'Notes', **extra}
    fetch.calls = []
    return fetch


class VersionFileTests(SimpleTestCase):
    def test_every_package_carries_the_version_file(self):
        current = script.read_version()
        self.assertEqual(version.current_version(), current)
        self.assertEqual(script.mismatches(current), [])

    def test_the_current_version_has_a_changelog_section(self):
        self.assertTrue(script.changelog_notes(script.read_version()))

    def test_bump_parts(self):
        self.assertEqual(script.next_version('1.2.3', 'patch'), '1.2.4')
        self.assertEqual(script.next_version('1.2.3', 'minor'), '1.3.0')
        self.assertEqual(script.next_version('1.2.3', 'major'), '2.0.0')
        self.assertEqual(script.next_version('1.2.3', '1.5.0-rc.1'), '1.5.0-rc.1')
        with self.assertRaises(script.VersionError):
            script.next_version('1.2.3', 'huge')

    def test_release_turns_unreleased_into_the_new_section(self):
        text = ('# Changelog\n\n## [Unreleased]\n\n### Fixed\n\n- A bug.\n\n## [1.0.0] - 2026-01-01\n\n- First.\n\n'
                '[Unreleased]: https://github.com/nirtuttnauer/ModelAnvil/compare/v1.0.0...HEAD\n'
                '[1.0.0]: https://github.com/nirtuttnauer/ModelAnvil/releases/tag/v1.0.0\n')
        out = script.release_changelog(text, '1.0.0', '1.0.1', '2026-02-02')
        self.assertIn('## [Unreleased]\n\n## [1.0.1] - 2026-02-02\n\n### Fixed\n\n- A bug.', out)
        self.assertEqual(script.changelog_notes('1.0.1', out), '### Fixed\n\n- A bug.')
        self.assertIn('[Unreleased]: https://github.com/nirtuttnauer/ModelAnvil/compare/v1.0.1...HEAD\n'
                      '[1.0.1]: https://github.com/nirtuttnauer/ModelAnvil/compare/v1.0.0...v1.0.1\n', out)
        with self.assertRaises(script.VersionError):
            script.release_changelog(out, '1.0.1', '1.0.2', '2026-02-03')  # nothing unreleased

    def test_release_notes_put_the_written_summary_above_the_changelog(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(script, 'SUMMARIES', Path(folder)):
            current = script.read_version()
            Path(folder, f'{current}.md').write_text('Who should update.\n')
            notes = script.release_notes(current)
            self.assertTrue(notes.startswith('Who should update.\n\n## Every change\n\n'))
            self.assertTrue(notes.endswith(script.changelog_notes(current)))

    def test_a_release_without_a_summary_fails_with_a_clear_message(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(script, 'SUMMARIES', Path(folder)):
            for text in (None, '  \n'):
                if text is not None:
                    Path(folder, '9.9.9.md').write_text(text)
                with self.assertRaisesRegex(script.VersionError, r'Version 9\.9\.9 has no release summary\. Write docs/releases/9\.9\.9\.md'):
                    script.release_summary('9.9.9')
            with mock.patch('sys.stderr', io.StringIO()) as err:  # bump stops before it writes anything
                self.assertEqual(script.main(['bump', '9.9.9']), 1)
            self.assertIn('docs/releases/9.9.9.md', err.getvalue())
            self.assertEqual(script.mismatches(script.read_version()), [])

    def test_a_release_without_a_sample_of_the_version_before_it_is_stopped(self):
        text = '## [Unreleased]\n\n## [0.3.0] - x\n\n## [0.2.1] - x\n\n## [0.2.0] - x\n\n## [0.1.0] - x\n'
        self.assertEqual(script.previous_releases('0.3.0', text), ['0.2.1', '0.2.0'])
        self.assertEqual(script.previous_releases('0.4.0', text), ['0.3.0', '0.2.1', '0.2.0'])
        current = script.read_version()
        script.check_upgrade_samples(current)
        with (tempfile.TemporaryDirectory() as folder, mock.patch.object(script, 'SAMPLES', Path(folder)),
              mock.patch.object(script, 'release_summary', return_value='Summary')):
            with self.assertRaisesRegex(script.VersionError, 'no sqlite sample of version'):
                script.check_tag(f'v{current}')
            with mock.patch('sys.stderr', io.StringIO()) as err:
                self.assertEqual(script.main(['bump', '9.9.9']), 1)
            self.assertIn('scripts/upgrade_sample.py', err.getvalue())
        self.assertEqual(script.read_version(), current)

    def test_tags(self):
        self.assertEqual(script.TAG.match('v1.2.3').group(1), '1.2.3')
        self.assertEqual(script.TAG.match('desktop-v1.2.3-rc.1').group(1), '1.2.3-rc.1')
        self.assertIsNone(script.TAG.match('1.2.3'))


class OnMainTests(SimpleTestCase):
    """A release tag on a commit that is not on main is refused."""

    def git(self, folder, *arguments):
        command = ['git', '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', '-c', 'commit.gpgsign=false', '-c', 'tag.gpgsign=false']
        return subprocess.run([*command, *arguments], cwd=folder, check=True, capture_output=True, text=True).stdout.strip()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.origin, self.clone = Path(folder.name, 'origin'), Path(folder.name, 'clone')
        self.origin.mkdir()
        self.git(self.origin, 'init', '-q', '-b', 'main')
        for text in ('one', 'two'):
            self.git(self.origin, 'commit', '-q', '--allow-empty', '-m', text)
        self.git(self.origin, 'checkout', '-q', '-b', 'side')
        self.git(self.origin, 'commit', '-q', '--allow-empty', '-m', 'side')
        self.git(self.origin, 'tag', '-a', 'v9.9.9', '-m', 'x')
        self.git(self.origin, 'checkout', '-q', 'main')
        self.git(folder.name, 'clone', '-q', str(self.origin), 'clone')

    def test_a_commit_on_main_passes(self):
        script.check_on_main('HEAD', self.clone)
        script.check_on_main('HEAD~1', self.clone)

    def test_a_commit_on_another_branch_is_refused(self):
        commit = script.tag_commit('v9.9.9', self.clone)
        self.assertEqual(commit, self.git(self.origin, 'rev-parse', 'side'))
        with self.assertRaisesRegex(script.VersionError, 'is not on main'):
            script.check_on_main(commit, self.clone)
        self.assertIsNone(script.tag_commit('v1.0.0', self.clone))

    def test_a_checkout_that_cannot_tell_is_refused(self):
        self.git(self.origin.parent, 'clone', '-q', '--depth', '1', self.origin.as_uri(), 'shallow')
        with self.assertRaisesRegex(script.VersionError, 'full history'):
            script.check_on_main('HEAD', self.origin.parent / 'shallow')
        self.git(self.clone, 'remote', 'remove', 'origin')
        with self.assertRaisesRegex(script.VersionError, 'does not know origin/main'):
            script.check_on_main('HEAD', self.clone)


class CompareTests(SimpleTestCase):
    def test_semantic_order(self):
        self.assertTrue(version.is_newer('0.10.0', '0.9.9'))
        self.assertTrue(version.is_newer('1.0.0', '1.0.0-rc.2'))
        self.assertTrue(version.is_newer('1.0.0-rc.10', '1.0.0-rc.2'))
        self.assertFalse(version.is_newer('1.0.0', '1.0.0'))
        self.assertFalse(version.is_newer('garbage', '1.0.0'))


@override_settings(MODELANVIL_OFFLINE=False, MODELANVIL_UPDATE_CHECK=True, MODELANVIL_UPDATE_FEED='')
class UpdateStatusTests(SimpleTestCase):
    def setUp(self):
        version.clear_cache()
        self.addCleanup(version.clear_cache)

    def test_newer_release_is_reported_and_cached(self):
        fetch = feed('v99.0.0')
        status = version.update_status(fetch=fetch, now=lambda: 1000)
        self.assertEqual((status['latest'], status['update_available'], status['checked']), ('99.0.0', True, True))
        self.assertEqual(status['current'], version.current_version())
        self.assertEqual(fetch.calls, [version.DEFAULT_FEED])
        version.update_status(fetch=fetch, now=lambda: 2000)
        self.assertEqual(len(fetch.calls), 1)
        version.update_status(fetch=fetch, now=lambda: 1000 + version.CACHE_SECONDS + 1)
        self.assertEqual(len(fetch.calls), 2)
        version.update_status(fetch=fetch, force=True, now=lambda: 1000 + version.CACHE_SECONDS + 2)
        self.assertEqual(len(fetch.calls), 3)

    def test_the_banner_answers_from_the_last_check_without_contacting_the_feed(self):
        fetch = feed('v99.0.0')
        status = version.update_status(fetch=fetch, cached_only=True)
        self.assertEqual((status['checked'], status['reason'], fetch.calls), (False, 'not_checked', []))
        version.update_status(fetch=fetch, now=lambda: 1000)
        status = version.update_status(fetch=fetch, cached_only=True, now=lambda: 1000 + version.CACHE_SECONDS * 10)
        self.assertEqual((status['latest'], status['update_available'], len(fetch.calls)), ('99.0.0', True, 1))

    def test_same_or_older_release_is_not_an_update(self):
        status = version.update_status(fetch=feed('v' + version.current_version()), force=True)
        self.assertFalse(status['update_available'])
        status = version.update_status(fetch=feed('v0.0.1'), force=True)
        self.assertFalse(status['update_available'])

    def test_unreachable_feed_is_not_an_error(self):
        def down(url, timeout):
            raise OSError('no route')
        status = version.update_status(fetch=down)
        self.assertEqual((status['checked'], status['reason'], status['update_available']), (False, 'unreachable', False))

    def test_feed_without_a_version_is_unreachable(self):
        status = version.update_status(fetch=feed('nightly'), force=True)
        self.assertEqual(status['reason'], 'unreachable')

    @override_settings(MODELANVIL_OFFLINE=True)
    def test_offline_never_asks(self):
        status = version.update_status(fetch=self.fail)
        self.assertEqual((status['checked'], status['reason']), (False, 'offline'))

    @override_settings(MODELANVIL_UPDATE_CHECK=False)
    def test_turned_off_never_asks(self):
        self.assertEqual(version.update_status(fetch=self.fail)['reason'], 'disabled')

    @override_settings(MODELANVIL_UPDATE_FEED='http://example.invalid/latest')
    def test_plain_http_feed_is_refused(self):
        self.assertEqual(version.update_status(fetch=self.fail)['reason'], 'insecure_feed')

    @override_settings(MODELANVIL_UPDATE_FEED='https://updates.example.invalid/latest.json')
    def test_desktop_style_manifest_feed(self):
        def fetch(url, timeout):
            return {'version': '99.1.0', 'notes': 'n', 'pub_date': '2026-12-09T00:00:00Z'}
        status = version.update_status(fetch=fetch)
        self.assertEqual((status['latest'], status['published_at']), ('99.1.0', '2026-12-09T00:00:00Z'))


@override_settings(ALLOWED_HOSTS=['testserver'], MODELANVIL_OFFLINE=True)
class UpdatesEndpointTests(TestCase):
    def setUp(self):
        version.clear_cache()
        self.addCleanup(version.clear_cache)
        self.addCleanup(set_active_tenant, None)

    def test_requires_sign_in_and_reports_the_version(self):
        client = APIClient()
        self.assertIn(client.get('/api/v1/updates/').status_code, (401, 403))
        tenant = Tenant.objects.create(slug='updates', name='Updates')
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=tenant, name='updates', role=Role.VIEWER,
                              secret_hash=hashed)
        client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
        response = client.get('/api/v1/updates/')
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body['current'], version.current_version())
        self.assertEqual((body['checked'], body['reason'], body['update_available']), (False, 'offline', False))

    def test_check_updates_command(self):
        out = io.StringIO()
        call_command('check_updates', stdout=out)
        self.assertIn(f'ModelAnvil {version.current_version()}', out.getvalue())
        self.assertIn('offline', out.getvalue())
