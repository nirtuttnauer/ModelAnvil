"""Record one nightly build on GitHub: a list of the last 30 nights, and one issue while it keeps failing.

    python scripts/nightly_report.py night.json --run-url URL --commit SHA     # in .github/workflows/nightly-build.yml

- The list is one open issue, "Nightly builds: the last 30 nights". Its text is replaced every night.
- The first failure opens "The nightly build is failing". Every further failure adds a comment to it, with the step
  and the log link, and the first night that passes closes it.

The repository is public, so anyone can open an issue with these titles. Only issues that this workflow's own account
opened are used.
"""
import argparse
import json
import os
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

NIGHTS = 30
LABEL = 'nightly-build'
HISTORY = 'Nightly builds: the last 30 nights'
FAILING = 'The nightly build is failing'
AUTHOR = 'github-actions[bot]'
DATA = re.compile(r'<!-- nights (\[.*\]) -->', re.DOTALL)


def github(method, path, body=None):
    request = urllib.request.Request(f'{os.environ["GITHUB_API_URL"]}/repos/{os.environ["GITHUB_REPOSITORY"]}/{path}', method=method,
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={'Authorization': f'Bearer {os.environ["GITHUB_TOKEN"]}', 'Accept': 'application/vnd.github+json'})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def plain(text, limit=300):
    """One line of text that can't break a table, mention anyone or close the hidden data block."""
    text = ' '.join(str(text or '').split())[:limit]
    return text.replace('|', '/').replace('`', "'").replace('<', '(').replace('>', ')').replace('@', '(at)')


def night(result, run_url, commit, now):
    return {'date': now.strftime('%Y-%m-%d'), 'status': result.get('status', 'failed'), 'step': plain(result.get('step'), 40),
            'error': plain(result.get('error')), 'minutes': result.get('minutes'), 'memory': result.get('peak_memory_gb'),
            'answer': plain(result.get('answer'), 80), 'commit': commit[:7], 'url': run_url}


def history_body(nights):
    lines = ['Every night a small model is built for real on a free GitHub machine, from a description to a deployed model that answers. '
             'See [the guide](../blob/main/docs/engineering/nightly-build.md).', '',
             f'{sum(n["status"] == "passed" for n in nights)} of the last {len(nights)} passed.', '',
             '| Night | Result | Minutes | Memory | Answer, or the step that failed | Commit |', '| --- | --- | --- | --- | --- | --- |']
    for n in nights:
        passed = n['status'] == 'passed'
        what = n['answer'] if passed else f'{n["step"]}: {n["error"]}'
        lines.append(f'| {n["date"]} | [{"Passed" if passed else "**Failed**"}]({n["url"]}) | {n["minutes"] if n["minutes"] is not None else "-"} '
                     f'| {str(n["memory"]) + " GB" if n["memory"] else "-"} | {what} | {n["commit"]} |')
    return '\n'.join(lines) + f'\n\n<!-- nights {json.dumps(nights)} -->\n'


def failure_text(entry):
    return (f'The nightly build of {entry["date"]} failed at **{entry["step"]}**: {entry["error"]}\n\n'
            f'[Log]({entry["url"]}), commit {entry["commit"]}. To run it on your own computer: `python scripts/nightly_build.py`.')


def report(entry, call=github):
    issues = [i for i in call('GET', f'issues?state=open&labels={LABEL}&per_page=100')
              if (i.get('user') or {}).get('login') == AUTHOR and 'pull_request' not in i]
    board = next((i for i in issues if i['title'] == HISTORY), None)
    failing = next((i for i in issues if i['title'] == FAILING), None)
    found = DATA.search((board or {}).get('body') or '')
    nights = [entry, *(json.loads(found.group(1)) if found else [])][:NIGHTS]
    if board:
        call('PATCH', f'issues/{board["number"]}', {'body': history_body(nights)})
    else:
        call('POST', 'issues', {'title': HISTORY, 'body': history_body(nights), 'labels': [LABEL]})
    if entry['status'] != 'passed':
        if failing:
            call('POST', f'issues/{failing["number"]}/comments', {'body': failure_text(entry)})
        else:
            call('POST', 'issues', {'title': FAILING, 'body': failure_text(entry), 'labels': [LABEL, 'bug']})
    elif failing:
        call('POST', f'issues/{failing["number"]}/comments', {'body': f'Passed again on {entry["date"]}: [run]({entry["url"]}).'})
        call('PATCH', f'issues/{failing["number"]}', {'state': 'closed', 'state_reason': 'completed'})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('result', type=Path)
    parser.add_argument('--run-url', required=True)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    try:
        result = json.loads(args.result.read_text())
    except (OSError, ValueError):
        result = {'status': 'failed', 'step': 'setup', 'error': 'The machine stopped before the build could write a result.'}
    report(night(result, args.run_url, args.commit, datetime.now(timezone.utc)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
