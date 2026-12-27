"""The nightly build's record on GitHub: one list of 30 nights, one issue while it fails, nothing from strangers."""
import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

from django.test import SimpleTestCase

spec = importlib.util.spec_from_file_location('nightly_report', Path(__file__).resolve().parents[2] / 'scripts' / 'nightly_report.py')
nightly_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nightly_report)

PASSED = {'status': 'passed', 'step': 'answer', 'error': '', 'minutes': 21.5, 'peak_memory_gb': 6.1, 'answer': 'billing'}
FAILED = {'status': 'failed', 'step': 'train', 'error': 'The training run failed.', 'minutes': 12.0, 'peak_memory_gb': 5.0}


class FakeGitHub:
    def __init__(self, *issues):
        self.issues, self.comments = [dict(issue) for issue in issues], []

    def __call__(self, method, path, body=None):
        if method == 'GET':
            return [issue for issue in self.issues if issue['state'] == 'open']
        if path == 'issues':
            self.issues.append({'number': len(self.issues) + 1, 'state': 'open', 'user': {'login': 'github-actions[bot]'}, **body})
        elif path.endswith('/comments'):
            self.comments.append((int(path.split('/')[1]), body['body']))
        else:
            next(i for i in self.issues if i['number'] == int(path.split('/')[1])).update(body)

    def titled(self, title):
        return [issue for issue in self.issues if issue['title'] == title]


class NightlyReportTests(SimpleTestCase):
    def report(self, github, result, day=0):
        when = datetime(2027, 1, 1, tzinfo=timezone.utc) + timedelta(days=day)
        nightly_report.report(nightly_report.night(result, f'https://example.test/runs/{day}', 'abcdef1234', when), github)

    def test_two_failures_in_a_row_update_one_issue_which_closes_when_a_night_passes(self):
        github = FakeGitHub()
        self.report(github, FAILED)
        self.report(github, FAILED, day=1)
        failing = github.titled(nightly_report.FAILING)
        self.assertEqual(len(failing), 1)
        self.assertIn('failed at **train**: The training run failed.', failing[0]['body'])
        self.assertIn('https://example.test/runs/0', failing[0]['body'])
        self.assertEqual([number for number, _ in github.comments], [failing[0]['number']])
        self.assertIn('https://example.test/runs/1', github.comments[0][1])
        self.report(github, PASSED, day=2)
        self.assertEqual(failing[0]['state'], 'closed')
        self.report(github, FAILED, day=3)
        self.assertEqual(len(github.titled(nightly_report.FAILING)), 2)

    def test_the_list_keeps_the_last_thirty_nights_in_one_issue(self):
        github = FakeGitHub()
        for day in range(33):
            self.report(github, PASSED if day % 2 else FAILED, day)
        board, = github.titled(nightly_report.HISTORY)
        self.assertEqual(board['body'].count('\n| 2027-'), 30)
        self.assertIn('15 of the last 30 passed.', board['body'])
        self.assertIn('| 2027-02-02 | [**Failed**](https://example.test/runs/32) | 12.0 | 5.0 GB | train: The training run failed. | abcdef1 |', board['body'])
        self.assertNotIn('2027-01-03', board['body'])

    def test_issues_from_anyone_else_are_ignored(self):
        github = FakeGitHub({'number': 1, 'state': 'open', 'title': nightly_report.HISTORY, 'body': '<!-- nights [{"bad": 1}] -->',
                             'user': {'login': 'someone'}})
        self.report(github, PASSED)
        self.assertEqual(github.issues[0]['body'], '<!-- nights [{"bad": 1}] -->')
        self.assertEqual(len(github.titled(nightly_report.HISTORY)), 2)

    def test_text_from_a_model_cannot_break_the_list_or_mention_anyone(self):
        github = FakeGitHub()
        self.report(github, {**PASSED, 'answer': 'hi | @someone\n--> <b>'})
        self.report(github, PASSED, day=1)
        body = github.titled(nightly_report.HISTORY)[0]['body']
        self.assertEqual(body.count('\n| 2027-'), 2)
        self.assertIn('hi / (at)someone --) (b)', body)
