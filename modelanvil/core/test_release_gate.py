"""What has to be true before a commit may become a release."""
from __future__ import annotations

import importlib.util
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest import mock

import yaml
from django.test import SimpleTestCase

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('release_gate_script', ROOT / 'scripts' / 'release_gate.py')
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)

COMMIT = 'a' * 40
ENV = {'GITHUB_REPOSITORY': 'owner/app', 'GITHUB_REF': 'refs/heads/main', 'GITHUB_SHA': COMMIT, 'GITHUB_EVENT_NAME': 'push'}
PROTECTED = {
    'protection_rules': [{'type': 'required_reviewers', 'reviewers': [{'type': 'User'}]}, {'type': 'branch_policy'}],
    'deployment_branch_policy': {'protected_branches': False, 'custom_branch_policies': True},
}


def run(name, conclusion='success', status='completed', number=1, app='github-actions'):
    return {'id': number, 'name': name, 'status': status, 'conclusion': conclusion, 'app': {'slug': app}}


class PlanTests(SimpleTestCase):
    def setUp(self):
        self.tag = f'v{gate.version.read_version()}'
        self.answers = {
            f'repos/owner/app/commits/{COMMIT}/pulls': [{'number': 7, 'merged_at': 'x', 'base': {'ref': 'main'}}],
            'repos/owner/app/environments/release': PROTECTED,
            'repos/owner/app/releases/latest': {'tag_name': 'v0.0.1'},
        }
        self.existing = None
        for name, value in (('check_on_main', None), ('check_tag', None)):
            patch = mock.patch.object(gate.version, name, return_value=value)
            setattr(self, name, patch.start())
            self.addCleanup(patch.stop)
        patch = mock.patch.object(gate.version, 'tag_commit', side_effect=lambda tag: self.existing)
        patch.start()
        self.addCleanup(patch.stop)

    def plan(self, **env):
        with redirect_stderr(StringIO()):
            return gate.plan({**ENV, **env}, self.answers.get)

    def test_a_reviewed_version_change_on_main_may_be_released(self):
        self.assertEqual(self.plan(), {'release': 'true', 'tag': self.tag, 'commit': COMMIT, 'previous': 'v0.0.1'})
        self.check_on_main.assert_called_once_with(COMMIT)
        self.existing = COMMIT  # an earlier run stopped after the tag
        self.assertEqual(self.plan()['release'], 'true')

    def test_a_tag_never_starts_a_release(self):
        with self.assertRaisesRegex(gate.GateError, "can't start a release"):
            self.plan(GITHUB_REF='refs/tags/v9.9.9')
        with self.assertRaisesRegex(gate.GateError, "can't start a release"):
            self.plan(GITHUB_REF='refs/tags/v9.9.9', GITHUB_EVENT_NAME='workflow_dispatch')

    def test_another_branch_gets_a_test_build_only(self):
        plan = self.plan(GITHUB_REF='refs/heads/feature', GITHUB_EVENT_NAME='workflow_dispatch')
        self.assertEqual((plan['release'], plan['tag']), ('false', ''))

    def test_a_published_version_is_left_alone(self):
        self.answers[f'repos/owner/app/releases/tags/{self.tag}'] = {'draft': False}
        self.assertEqual(self.plan()['release'], 'false')

    def test_a_commit_off_main_is_refused(self):
        self.check_on_main.side_effect = gate.version.VersionError('not on main')
        with self.assertRaisesRegex(gate.version.VersionError, 'not on main'):
            self.plan()

    def test_a_commit_nobody_reviewed_is_refused(self):
        for pulls in ([], [{'number': 7, 'merged_at': None, 'base': {'ref': 'main'}}], [{'number': 7, 'merged_at': 'x', 'base': {'ref': 'side'}}]):
            self.answers[f'repos/owner/app/commits/{COMMIT}/pulls'] = pulls
            with self.assertRaisesRegex(gate.GateError, 'merged pull request'):
                self.plan()

    def test_a_tag_on_another_commit_is_refused(self):
        self.existing = 'b' * 40
        with self.assertRaisesRegex(gate.GateError, 'another commit'):
            self.plan()

    def test_signing_without_a_reviewer_is_refused(self):
        for environment, message in (
            (None, 'There is no "release" environment'),
            ({**PROTECTED, 'protection_rules': [{'type': 'branch_policy'}]}, 'no required reviewer'),
            ({**PROTECTED, 'deployment_branch_policy': None}, 'accepts every branch'),
        ):
            self.answers['repos/owner/app/environments/release'] = environment
            with self.assertRaisesRegex(gate.GateError, message):
                self.plan()


class RequiredCheckTests(SimpleTestCase):
    def wait(self, *answers):
        """Each answer is one look at the checks, half a minute apart; the last one stays."""
        looks, now = list(answers), [0]

        def api(path):
            return {'check_runs': looks.pop(0) if len(looks) > 1 else looks[0]}

        def sleep(seconds):
            now[0] += seconds

        with redirect_stderr(StringIO()):
            gate.wait_for_checks('owner/app', COMMIT, api, clock=lambda: now[0], sleep=sleep)
        return now[0]

    def test_the_names_are_real_jobs(self):
        jobs = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())['jobs']
        self.assertEqual(set(gate.REQUIRED_CHECKS) - set(jobs), set())

    def test_passes_when_all_passed(self):
        self.assertEqual(self.wait([run(name) for name in gate.REQUIRED_CHECKS]), 0)

    def test_waits_for_a_running_and_for_a_cancelled_check(self):
        done = [run(name) for name in gate.REQUIRED_CHECKS]
        self.assertEqual(self.wait([], [run('lint', None, 'in_progress'), *done[1:]], [run('lint', 'cancelled'), *done[1:]], done), 90)

    def test_a_failed_check_stops_the_release(self):
        done = [run(name) for name in gate.REQUIRED_CHECKS]
        with self.assertRaisesRegex(gate.GateError, r'backend \(failure\)'):
            self.wait([*done, run('backend', 'failure', number=2)])
        with self.assertRaisesRegex(gate.GateError, r'backend \(skipped\)'):
            self.wait([*done, run('backend', 'skipped', number=2)])

    def test_a_missing_check_stops_the_release_after_an_hour(self):
        with self.assertRaisesRegex(gate.GateError, 'Still waiting after an hour for: lint'):
            self.wait([run(name) for name in gate.REQUIRED_CHECKS[1:]])

    def test_a_check_from_another_app_does_not_count(self):
        with self.assertRaisesRegex(gate.GateError, 'lint'):
            self.wait([run('lint', app='somebody'), *[run(name) for name in gate.REQUIRED_CHECKS[1:]]])
