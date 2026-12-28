"""Build a model from public messages that people labelled, through the same tools an agent uses, and write a report.

    python scripts/own_data_build.py --url http://127.0.0.1:8000 --out docs/engineering/verification/own-data-build
    (the API key is read from MODELANVIL_API_KEY; add --prepare-only to just make the CSV)

The rows come from MASSIVE 1.0 (Amazon, CC BY 4.0), English: short requests to a voice assistant, written and labelled
by people. The rows are chosen by a fixed seed before anything is trained, and the report is written whatever the result.
This checks that the product works from file to scorecard on one dataset. It is not a benchmark.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import tarfile
import time
from urllib.request import Request, urlopen

SOURCE = 'https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz'
SHA256 = '7df623fd2d300a4d235d6ee5bd396c9a28258d3a0ccb29abdb054506eba153f8'
MEMBER = '1.0/data/en-US.jsonl'
LABELS = ('alarm', 'calendar', 'email', 'lists', 'music', 'news', 'takeaway', 'transport', 'weather')
PER_LABEL, SEED, TEST_CASES = 60, 20261227, 100
DESCRIPTION = 'Sort requests to a voice assistant by the part of the app that should handle them.'
FINISHED = ('completed', 'failed', 'cancelled')


def fetch(cache):
    """The published archive, refused when its bytes are not the ones this script was written for."""
    if not cache.exists():
        with urlopen(SOURCE, timeout=120) as response:
            cache.write_bytes(response.read())
    data = cache.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit(f'{cache} is not the expected download. Delete it and run again.')
    return data


def choose(archive):
    """The same rows on every run: a fixed number per label, drawn with a fixed seed, in a mixed order."""
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as files:
        rows = [json.loads(line) for line in files.extractfile(MEMBER)]
    draw, chosen = random.Random(SEED), []
    for label in LABELS:
        messages = sorted({row['utt'] for row in rows if row['scenario'] == label})
        chosen += [(message, label) for message in draw.sample(messages, PER_LABEL)]
    draw.shuffle(chosen)
    return chosen


def as_csv(rows):
    text = io.StringIO()
    writer = csv.writer(text, lineterminator='\n')
    writer.writerow(('message', 'label'))
    writer.writerows(rows)
    return text.getvalue()


class Tools:
    def __init__(self, url, key, project=''):
        self.url, self.count = url.rstrip('/'), 0
        self.headers = {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream'}
        self.use(project)

    def use(self, project):
        self.project = {'project_id': project} if project else {}
        if project:
            self.headers['X-Project-ID'] = project

    def post(self, path, body):
        with urlopen(Request(self.url + path, json.dumps(body).encode(), self.headers), timeout=300) as response:
            return json.load(response)

    def call(self, tool, /, **arguments):
        self.count += 1
        body = {'jsonrpc': '2.0', 'id': self.count, 'method': 'tools/call', 'params': {'name': tool, 'arguments': {**self.project, **arguments}}}
        answer = self.post('/mcp', body)
        result = answer.get('result') or {}
        if 'error' in answer or result.get('isError'):
            raise SystemExit(f'{tool} was refused: {json.dumps(answer.get("error") or result.get("content"))[:1500]}')
        return result.get('structuredContent') or json.loads(result['content'][0]['text'])


def computer():
    def ask(*command):
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ''
    memory = int(ask('sysctl', '-n', 'hw.memsize') or os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES'))
    return {'chip': ask('sysctl', '-n', 'machdep.cpu.brand_string') or platform.processor() or platform.machine(),
            'memory_gb': round(memory / 1024 ** 3), 'system': platform.platform(), 'commit': ask('git', 'rev-parse', 'HEAD')}


def percent(value):
    return 'unknown' if value is None else f'{value * 100:.0f}%'


def report(record):
    build, about = record['build'], record['computer']
    result, split = build.get('evaluation') or {}, build.get('split') or {}
    lines = [
        '# A build from messages people wrote and labelled', '',
        f'Run on {record["started_at"]} at commit `{about["commit"]}`, by `scripts/own_data_build.py`.', '',
        f'- **Status:** {build["status"]}{" (" + build["error"] + ")" if build.get("error") else ""}',
        f'- **Outcome:** {(build.get("verdict") or "no verdict").replace("_", " ")}',
        f'- **Test cases:** {result.get("cases", 0)}, all set aside from the file before training',
        f'- **Trained model:** {result.get("trained_passed", 0)} right ({percent(result.get("trained_score"))})',
        f'- **Base model with written instructions:** {result.get("base_passed", 0)} right ({percent(result.get("base_score"))})',
        f'- **Rows:** {split.get("file_rows", 0)} in the file, {split.get("train", 0)} trained on, {split.get("test", 0)} tested, '
        f'{sum((split.get("dropped") or {}).values())} dropped, {split.get("teacher", 0)} written by a teacher',
        f'- **Teacher:** {build.get("teacher_model") or ("the best local chat model" if split.get("teacher") else "none used")}',
        f'- **Time:** {record["minutes"]} minutes from start to finish',
        f'- **Computer:** {about["chip"]}, {about["memory_gb"]} GB memory, {about["system"]}', '',
        '| Step | State | Note |', '| --- | --- | --- |',
        *(f'| {step["id"].replace("_", " ")} | {step["state"]} | {step["note"]} |' for step in build['steps']), '',
        '## Data', '',
        f'[MASSIVE 1.0]({SOURCE}) by Amazon, English file, CC BY 4.0; its text comes from SLURP, CC BY 4.0. SHA-256 of the download: `{SHA256}`. '
        f'{PER_LABEL} different messages for each of {len(LABELS)} labels ({", ".join(LABELS)}), drawn with seed {SEED} before any training. '
        f'SHA-256 of the CSV: `{record["csv_sha256"]}`.', '',
        '## Run it again', '', '```sh', 'MODELANVIL_API_KEY=... python scripts/own_data_build.py --url http://127.0.0.1:8000 --out OUT_FOLDER', '```', '',
        'This is one run on one dataset. It shows that the path from a file to a scorecard works. It does not show how well other data will do.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--project', default='', help='project id, when the key can use more than one')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('/tmp/massive-1.0.tar.gz'))
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    content = as_csv(choose(fetch(args.cache)))
    (args.out / 'examples.csv').write_text(content, encoding='utf-8')
    if args.prepare_only:
        return print(args.out / 'examples.csv')
    tools = Tools(args.url, os.environ['MODELANVIL_API_KEY'], args.project)
    if not args.project:
        projects = tools.call('list_projects')['items']
        if len(projects) != 1:
            raise SystemExit('Choose a project with --project: ' + ', '.join(f'{item["id"]} ({item["name"]})' for item in projects))
        tools.use(projects[0]['id'])
    stamp = time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())
    saved = tools.call('upload_dataset', name=f'Voice assistant requests {stamp}', content=content, format='csv',
                       message_column='message', answer_column='label', test_percent=0)
    # The job and labels are the ones ModelAnvil reads from the file; only the size of the blind test is chosen here.
    drafted = tools.post('/api/v1/model-specs/draft/', {'description': DESCRIPTION, 'dataset_revision': saved['revision']['id']})
    began = time.monotonic()
    build = tools.call('start_model_build', spec={**drafted['spec'], 'test_cases': TEST_CASES}, dataset_revision=saved['revision']['id'],
                       review='skip', deploy='never')
    print('Build', build['build_id'], flush=True)
    step = ''
    while build['status'] not in FINISHED:
        time.sleep(5)
        build = tools.call('get_model_build', build_id=build['build_id'])
        if build['step'] != step:
            step = build['step']
            print(f'{(time.monotonic() - began) / 60:6.1f} min  {step}', flush=True)
    record = {'started_at': f'{stamp} UTC', 'minutes': round((time.monotonic() - began) / 60, 1), 'computer': computer(),
              'csv_sha256': hashlib.sha256(content.encode()).hexdigest(), 'build': build}
    (args.out / 'result.json').write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    (args.out / 'README.md').write_text(report(record), encoding='utf-8')
    print(args.out / 'README.md')


if __name__ == '__main__':
    main()
