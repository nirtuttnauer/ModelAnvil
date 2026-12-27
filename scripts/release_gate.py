"""Decide whether this commit may become a release. Every trigger of the Desktop workflow runs it first.

    python scripts/release_gate.py plan      # prints release=true|false, tag, commit, previous
    python scripts/release_gate.py wait COMMIT   # waits for the commit's required checks

A release needs all of these; anything that can't be confirmed stops it:

- the run is for the main branch (any other branch gets a test build),
- the commit is on main and came in through a merged pull request,
- VERSION, every package and the changelog agree (scripts/version.py tag-check),
- the "release" environment asks a person for approval and only accepts main,
- the commit's required checks passed.

It reads GitHub through the `gh` command and changes nothing.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import version  # noqa: E402

ENVIRONMENT = 'release'
# The checks the main branch requires. modelanvil/core/test_release_gate.py compares them with ci.yml.
REQUIRED_CHECKS = ('lint', 'backend', 'frontend', 'production', 'pgvector', 'golden-path')
WAIT_SECONDS = 60 * 60
POLL_SECONDS = 30


class GateError(Exception):
    pass


def github(path: str):
    """GET one API page. None when GitHub answers 404."""
    result = subprocess.run(['gh', 'api', path], capture_output=True, text=True)
    if result.returncode:
        if 'HTTP 404' in result.stderr:
            return None
        raise GateError(f'GitHub did not answer {path}: {result.stderr.strip()[:300]}')
    return json.loads(result.stdout)


def merged_pull_request(repo: str, commit: str, api=github) -> int:
    for pull in api(f'repos/{repo}/commits/{commit}/pulls') or []:
        if pull.get('merged_at') and pull.get('base', {}).get('ref') == 'main':
            return pull['number']
    raise GateError(f'{commit[:12]} did not reach main through a merged pull request, so nobody reviewed it.')


def check_environment(repo: str, api=github) -> None:
    """A missing environment would be made on the spot, without any protection, so it has to exist already."""
    environment = api(f'repos/{repo}/environments/{ENVIRONMENT}')
    how = 'See "Who can release" in CONTRIBUTING.md.'
    if environment is None:
        raise GateError(f'There is no "{ENVIRONMENT}" environment, so nobody would be asked before signing. {how}')
    rules = environment.get('protection_rules') or []
    if not any(rule.get('type') == 'required_reviewers' and rule.get('reviewers') for rule in rules):
        raise GateError(f'The "{ENVIRONMENT}" environment names no required reviewer. {how}')
    if not environment.get('deployment_branch_policy'):
        raise GateError(f'The "{ENVIRONMENT}" environment accepts every branch. Limit it to main. {how}')


def check_state(repo: str, commit: str, api=github) -> dict[str, str]:
    """The latest result of each required check: success, waiting, or what went wrong."""
    runs = []
    for page in range(1, 11):
        found = (api(f'repos/{repo}/commits/{commit}/check-runs?filter=latest&per_page=100&page={page}') or {}).get('check_runs', [])
        runs += [run for run in found if run.get('app', {}).get('slug') == 'github-actions']
        if len(found) < 100:
            break
    state = {}
    for name in REQUIRED_CHECKS:
        # A re-run adds a new result with a higher id; a pull request's own run can share the commit.
        latest = max((run for run in runs if run['name'] == name), key=lambda run: run['id'], default=None)
        if latest is None or latest['status'] != 'completed':
            state[name] = 'waiting'
        else:
            state[name] = latest['conclusion']
    return state


def wait_for_checks(repo: str, commit: str, api=github, *, clock=time.monotonic, sleep=time.sleep) -> None:
    deadline = clock() + WAIT_SECONDS
    while True:
        state = check_state(repo, commit, api)
        # A cancelled check is started again by hand or by the retry workflow, so it gets the rest of the hour.
        failed = {name: result for name, result in state.items() if result not in ('success', 'waiting', 'cancelled')}
        if failed:
            raise GateError('Required checks did not pass: ' + ', '.join(f'{name} ({result})' for name, result in failed.items()))
        if all(result == 'success' for result in state.values()):
            print('Every required check passed: ' + ', '.join(REQUIRED_CHECKS), file=sys.stderr)
            return
        open_checks = [name for name, result in state.items() if result != 'success']
        if clock() >= deadline:
            raise GateError('Still waiting after an hour for: ' + ', '.join(open_checks))
        print('Waiting for: ' + ', '.join(open_checks), file=sys.stderr)
        sleep(POLL_SECONDS)


def plan(env: dict[str, str], api=github) -> dict[str, str]:
    repo, ref, commit = env['GITHUB_REPOSITORY'], env['GITHUB_REF'], env['GITHUB_SHA']
    if ref != 'refs/heads/main':
        if env['GITHUB_EVENT_NAME'] == 'workflow_dispatch' and ref.startswith('refs/heads/'):
            return {'release': 'false', 'tag': '', 'commit': commit, 'previous': ''}
        raise GateError(f'{ref} can\'t start a release. Merge the version change to main.')
    tag = f'v{version.read_version()}'
    published = api(f'repos/{repo}/releases/tags/{tag}')
    if published and not published.get('draft'):
        print(f'{tag} is already published; nothing to release.', file=sys.stderr)
        return {'release': 'false', 'tag': '', 'commit': commit, 'previous': ''}
    version.check_tag(tag)
    version.check_on_main(commit)
    existing = version.tag_commit(tag)
    if existing and existing != commit:
        raise GateError(f'{tag} already points to {existing[:12]}, another commit. Bump the version, or have the owner delete that tag.')
    number = merged_pull_request(repo, commit, api)
    check_environment(repo, api)
    latest = api(f'repos/{repo}/releases/latest')
    print(f'{commit[:12]} came from pull request {number} and may become {tag}.', file=sys.stderr)
    return {'release': 'true', 'tag': tag, 'commit': commit, 'previous': latest['tag_name'] if latest else ''}


def main(argv: list[str]) -> int:
    try:
        if argv == ['plan']:
            for key, value in plan(dict(os.environ)).items():
                print(f'{key}={value}')
        elif len(argv) == 2 and argv[0] == 'wait':
            wait_for_checks(os.environ['GITHUB_REPOSITORY'], argv[1])
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except (GateError, version.VersionError, OSError, KeyError) as error:
        print(f'::error::{error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
