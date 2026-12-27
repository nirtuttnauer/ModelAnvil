"""Re-run CI jobs that GitHub cancelled because it had no machine for them.

    python scripts/retry_machine_shortage.py --repo owner/name --run-id 123

A shortage is a job that was cancelled before its first step and that GitHub
itself marked as never acquired by a hosted runner. Nothing else is retried:
if any other job in the run failed, the run keeps its result. A run gets two
retries at most. Either way the commit gets a "Build machines" status, so a
red run caused by a shortage can be told apart from a broken change.
"""
import argparse
import json
import os
import subprocess

MAX_RETRIES = 2
STATUS = 'Build machines'
NOT_ACQUIRED = 'was not acquired by Runner'
BAD = ('failure', 'timed_out', 'startup_failure', 'action_required')


def api(path, method='GET', **fields):
    command = ['gh', 'api', '-X', method, path]
    for name, value in fields.items():
        command += ['-f', f'{name}={value}']
    output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    return json.loads(output) if output.strip() else None


def is_shortage(job, messages):
    """True when GitHub never gave this job a machine."""
    return (job['conclusion'] == 'cancelled' and not job.get('steps') and not job.get('runner_name')
            and any(NOT_ACQUIRED in message for message in messages))


def decide(jobs, messages, attempt):
    """(action, names of jobs without a machine); action is none, retry, broken or give-up.

    `messages` maps a job id to GitHub's annotations on it, `attempt` starts at 1.
    """
    short = [job['name'] for job in jobs if is_shortage(job, messages.get(job['id'], []))]
    if not short:
        return 'none', short
    if any(job['conclusion'] in BAD for job in jobs):
        return 'broken', short
    return ('retry' if attempt <= MAX_RETRIES else 'give-up'), short


def describe(action, short, attempt):
    """(commit status state, text) for a run that met a shortage."""
    names = ', '.join(short)
    if action == 'retry':
        return 'pending', f'GitHub had no machine for {names}. Retry {attempt} of {MAX_RETRIES} started.'
    if action == 'give-up':
        return 'error', f'GitHub had no machine for {names} after {MAX_RETRIES} retries. No check failed.'
    return 'error', f'GitHub had no machine for {names}. Not retried, because another job failed.'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--repo', required=True)
    parser.add_argument('--run-id', required=True, type=int)
    args = parser.parse_args()
    run_path = f'repos/{args.repo}/actions/runs/{args.run_id}'
    run = api(run_path)
    attempt = run['run_attempt']
    # This attempt's jobs, including those carried over from earlier attempts.
    jobs = api(f'{run_path}/attempts/{attempt}/jobs?per_page=100')['jobs']
    waiting = [job for job in jobs if job['conclusion'] == 'cancelled' and not job.get('steps')]
    messages = {job['id']: [note['message'] or '' for note in api(f"repos/{args.repo}/check-runs/{job['id']}/annotations")]
                for job in waiting}
    action, short = decide(jobs, messages, attempt)

    status_path = f"repos/{args.repo}/statuses/{run['head_sha']}"
    context = f"{STATUS} ({run['name']})"
    if action == 'none':
        # Close the status a retry left open: a machine was found, whatever the checks then said.
        latest = next((item for item in api(f"repos/{args.repo}/commits/{run['head_sha']}/statuses?per_page=100")
                       if item['context'] == context), None)
        if latest and latest['state'] != 'success':
            api(status_path, 'POST', state='success', context=context, target_url=run['html_url'],
                description=f'GitHub had no machine at first, then found one on attempt {attempt}.')
        print('No machine shortage in this run.')
        return
    state, text = describe(action, short, attempt)
    if action == 'retry':
        api(f'{run_path}/rerun-failed-jobs', 'POST')
    api(status_path, 'POST', state=state, context=context, target_url=run['html_url'], description=text[:140])
    print(text)
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with open(summary, 'a', encoding='utf-8') as handle:
            handle.write(f"### Machine shortage\n\n{text}\n\n[{run['name']} run]({run['html_url']})\n")


if __name__ == '__main__':
    main()
