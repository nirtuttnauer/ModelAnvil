"""What CI builds, what it retries, and that the documented checks exist."""
import re
import subprocess
import tempfile
from pathlib import Path
from unittest import mock

import yaml
from django.test import SimpleTestCase

from scripts import ci_changes, retry_machine_shortage as retry

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / '.github' / 'workflows'


def workflow(name):
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding='utf-8'))


def images(paths):
    return [image['name'] for image in ci_changes.plan(paths)['images']]


class ChangePlanTests(SimpleTestCase):
    def test_a_web_change_builds_no_installer_and_no_runner_image(self):
        paths = ['web/src/pages/ChatPage.tsx']
        self.assertFalse(ci_changes.plan(paths)['desktop'])
        self.assertEqual(images(paths), ['api', 'web'])

    def test_desktop_packaging_and_dependency_changes_build_the_installers(self):
        for path in ('desktop/src-tauri/src/main.rs', 'desktop/scripts/prepare_backend.py', 'requirements.txt',
                     'requirements.desktop.txt', 'web/package-lock.json', 'modelanvil/desktop.py', 'VERSION',
                     '.github/actions/desktop-build/action.yml', '.github/workflows/ci.yml'):
            with self.subTest(path):
                self.assertTrue(ci_changes.plan(['README.md', path])['desktop'])

    def test_a_server_change_builds_every_image_but_no_installer(self):
        paths = ['modelanvil/api/views.py']
        self.assertFalse(ci_changes.plan(paths)['desktop'])
        self.assertEqual(images(paths), ['api', 'web', 'runner', 'runner-gpu'])

    def test_a_document_change_builds_neither(self):
        self.assertEqual(ci_changes.plan(['README.md', 'docs/agents.md']), {'desktop': False, 'images': []})

    def test_every_file_an_image_copies_triggers_that_image(self):
        for image in ci_changes.IMAGES:
            text = (ROOT / image['file']).read_text(encoding='utf-8')
            for line in re.findall(r'^COPY (?!--from)(.+)$', text, re.MULTILINE):
                for source in line.split()[:-1]:
                    path = source.replace('*', '').removeprefix('./')
                    path += '/x' if (ROOT / path).is_dir() else ''
                    with self.subTest(image=image['name'], source=source):
                        self.assertIn(image['name'], images([path]))

    def test_changed_paths_reads_the_branch_and_both_names_of_a_rename(self):
        with tempfile.TemporaryDirectory() as folder:
            def git(*args):
                return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', *args],
                                      cwd=folder, check=True, capture_output=True, text=True).stdout.strip()
            git('init', '-q')
            (Path(folder) / 'desktop').mkdir()
            (Path(folder) / 'desktop' / 'a.txt').write_text('same text\n' * 20)
            git('add', '.')
            git('commit', '-qm', 'base')
            base = git('rev-parse', 'HEAD')
            git('mv', 'desktop/a.txt', 'moved.txt')
            git('commit', '-qm', 'move')
            real = subprocess.run
            with mock.patch.object(ci_changes.subprocess, 'run', lambda *a, **k: real(*a, cwd=folder, **k)):
                self.assertEqual(ci_changes.changed_paths(base), ['desktop/a.txt', 'moved.txt'])


class WorkflowTests(SimpleTestCase):
    def setUp(self):
        self.jobs = workflow('ci.yml')['jobs']

    def test_images_do_not_wait_for_the_installers(self):
        needs = set(self.jobs['docker']['needs'])
        self.assertFalse({name for name in needs if name.startswith('desktop')})
        self.assertLessEqual({'lint', 'backend', 'production', 'frontend', 'pgvector', 'golden-path', 'deploy-validation'}, needs)

    def test_a_failed_installer_build_fails_the_run(self):
        for name in ('desktop-macos', 'desktop-windows', 'desktop-linux'):
            self.assertNotIn('continue-on-error', self.jobs[name])

    def test_required_checks_in_the_guide_are_jobs_that_always_run(self):
        guide = (ROOT / 'CONTRIBUTING.md').read_text(encoding='utf-8')
        table = guide.split('| Required check |', 1)[1].split('\n\n', 1)[0]
        required = re.findall(r'^\| `([\w-]+)` \|', table, re.MULTILINE)
        self.assertEqual(sorted(required), ['backend', 'frontend', 'golden-path', 'lint', 'pgvector', 'production'])
        for name in required:
            self.assertNotIn('if', self.jobs[name])

    def test_retries_watch_workflows_that_exist(self):
        # YAML reads the bare key "on" as true.
        watched = workflow('retry-machine-shortage.yml')[True]['workflow_run']['workflows']
        self.assertEqual(watched, [workflow('ci.yml')['name'], workflow('e2e.yml')['name']])


def job(name, conclusion='success', steps=5, runner='GitHub Actions 1', number=1):
    return {'id': number, 'name': name, 'conclusion': conclusion, 'steps': [{}] * steps, 'runner_name': runner}


class RetryTests(SimpleTestCase):
    # The values GitHub returned for run 52126726942 on 27 December 2026.
    lost = job('desktop-macos', 'cancelled', steps=0, runner='', number=7)
    notes = {7: ['The job was not acquired by Runner of type hosted even after multiple attempts',
                 'Due to capacity constraints, jobs targeting macOS arm64 runners may experience longer queue times.']}

    def test_a_job_without_a_machine_is_retried_twice_and_no_more(self):
        jobs = [job('backend'), self.lost, job('docker', 'skipped', steps=0, runner='')]
        self.assertEqual([retry.decide(jobs, self.notes, attempt)[0] for attempt in (1, 2, 3)], ['retry', 'retry', 'give-up'])

    def test_a_failed_test_is_never_re_run(self):
        self.assertEqual(retry.decide([job('backend', 'failure')], {}, 1), ('none', []))
        for conclusion in ('failure', 'timed_out'):
            self.assertEqual(retry.decide([job('backend', conclusion), self.lost], self.notes, 1), ('broken', ['desktop-macos']))

    def test_a_job_somebody_cancelled_is_not_a_shortage(self):
        self.assertEqual(retry.decide([self.lost], {7: ['The run was canceled by @someone.']}, 1)[0], 'none')
        started = job('desktop-macos', 'cancelled', steps=3, number=7)
        self.assertEqual(retry.decide([started], self.notes, 1)[0], 'none')

    def run_main(self, jobs, attempt, conclusion='failure', statuses=()):
        calls = []

        def api(path, method='GET', **fields):
            if method == 'POST':
                calls.append((path.rsplit('/', 1)[-1], fields.get('state')))
                return None
            if path.endswith('/annotations'):
                return [{'message': text} for text in self.notes.get(int(path.split('/')[-2]), [])]
            if '/statuses' in path:
                return list(statuses)
            if '/jobs' in path:
                return {'jobs': jobs}
            return {'run_attempt': attempt, 'head_sha': 'abc', 'name': 'CI', 'html_url': 'https://example.invalid', 'conclusion': conclusion}
        with mock.patch.object(retry, 'api', api), mock.patch.dict('os.environ', {'GITHUB_STEP_SUMMARY': ''}), \
                mock.patch('sys.argv', ['retry', '--repo', 'o/r', '--run-id', '1']), mock.patch('builtins.print'):
            retry.main()
        return calls

    def test_the_commit_is_labelled(self):
        self.assertEqual(self.run_main([self.lost], 1), [('rerun-failed-jobs', None), ('abc', 'pending')])
        self.assertEqual(self.run_main([self.lost], 3), [('abc', 'error')])
        self.assertEqual(self.run_main([self.lost, job('lint', 'failure')], 1), [('abc', 'error')])

    def test_the_label_closes_once_a_machine_was_found(self):
        waiting = [{'context': 'Build machines (CI)', 'state': 'pending'}]
        self.assertEqual(self.run_main([job('desktop-macos')], 2, 'success', waiting), [('abc', 'success')])
        self.assertEqual(self.run_main([job('desktop-macos')], 2, 'success'), [])
