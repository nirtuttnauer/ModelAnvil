"""Build a model from public messages that people labelled, through the same tools an agent uses, and write a report.

    python scripts/own_data_build.py --model-dir <folder> --home <new folder> --out docs/engineering/verification/own-data-build

It starts ModelAnvil itself with fresh data in --home; --model-dir holds the base model's files, already downloaded. It needs
requirements.gpu.txt and a computer that can train. Before the build it times the check of 1,000 rows. When memory or disk
runs low it stops ModelAnvil and keeps the data: the same command carries on from there.

To use a ModelAnvil that already runs, give --url instead of the two folders; the API key is read from MODELANVIL_API_KEY.
--prepare-only just makes the CSV.

The rows come from MASSIVE 1.0 (Amazon, CC BY 4.0), English: short requests to a voice assistant, written and labelled
by people. The rows are chosen by a fixed seed before anything is trained, and the report is written whatever the result.
This checks that the product works from file to scorecard on one dataset. It is not a benchmark.
"""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
from urllib.request import ProxyHandler, Request, build_opener, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modelanvil.ops.system_monitor import memory_sample  # noqa: E402

SOURCE = 'https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz'
SHA256 = '7df623fd2d300a4d235d6ee5bd396c9a28258d3a0ccb29abdb054506eba153f8'
MEMBER = '1.0/data/en-US.jsonl'
LABELS = ('alarm', 'calendar', 'email', 'lists', 'music', 'news', 'takeaway', 'transport', 'weather')
PER_LABEL, SEED, TEST_CASES = 60, 20261227, 100
DESCRIPTION = 'Sort requests to a voice assistant by the part of the app that should handle them.'
FINISHED = ('completed', 'failed', 'cancelled')
GB = 1024 ** 3
MOST_ROWS = 1000  # the most rows a build takes, and the number the check before the start is timed on


def fetch(cache):
    """The published archive, refused when its bytes are not the ones this script was written for."""
    if not cache.exists():
        with urlopen(SOURCE, timeout=120) as response:
            cache.write_bytes(response.read())
    data = cache.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit(f'{cache} is not the expected download. Delete it and run again.')
    return data


def published(archive):
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as files:
        return [json.loads(line) for line in files.extractfile(MEMBER)]


def many(rows):
    """1,000 different messages, only to time the check. Nothing is built from them."""
    named = sorted({(row['utt'], row['scenario']) for row in rows if row['scenario'] in LABELS})
    return random.Random(SEED).sample(named, MOST_ROWS)


def choose(rows):
    """The same rows on every run: a fixed number per label, drawn with a fixed seed, in a mixed order."""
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

    def ask(self, path, body=None):
        request = Request(self.url + path, None if body is None else json.dumps(body).encode(), self.headers)
        with build_opener(ProxyHandler({})).open(request, timeout=300) as response:
            return json.load(response)

    def call(self, tool, /, **arguments):
        self.count += 1
        body = {'jsonrpc': '2.0', 'id': self.count, 'method': 'tools/call', 'params': {'name': tool, 'arguments': {**self.project, **arguments}}}
        answer = self.ask('/mcp', body)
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


def swap_used():
    try:
        if sys.platform == 'darwin':
            text = subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True, timeout=10).stdout
            number, unit = re.search(r'used = ([\d.]+)([KMG])', text).groups()
            return float(number) * {'K': 1024, 'M': 1024 ** 2, 'G': GB}[unit]
        values = dict(re.findall(r'^(\w+):\s+(\d+) kB', Path('/proc/meminfo').read_text(), re.M))
        return (int(values['SwapTotal']) - int(values['SwapFree'])) * 1024
    except (OSError, TypeError, AttributeError, KeyError, subprocess.SubprocessError):
        return 0


class Watch(threading.Thread):
    """Writes memory, swap and free disk down every five seconds, and calls ``stop`` once when one falls under its floor."""

    def __init__(self, folder, stop, memory_floor, disk_floor):
        super().__init__(daemon=True)
        self.folder, self.stop, self.memory_floor, self.disk_floor = folder, stop, memory_floor, disk_floor
        self.step, self.reason, self.over = 'start', '', threading.Event()

    def run(self):
        path = self.folder / 'measurements.csv'
        fresh = not path.exists()
        with path.open('a', newline='') as file:
            rows = csv.writer(file)
            if fresh:
                rows.writerow(('time_utc', 'step', 'free_disk_gb', 'memory_available_gb', 'memory_used_gb', 'swap_used_gb'))
            while not self.over.wait(5):
                memory, disk = memory_sample(), shutil.disk_usage(self.folder).free / GB
                available, used = ((memory[key] or 0) / GB for key in ('available_bytes', 'used_bytes'))
                rows.writerow((datetime.now(timezone.utc).isoformat(timespec='seconds'), self.step, *(f'{value:.2f}' for value in (disk, available, used, swap_used() / GB))))
                file.flush()
                if available < self.memory_floor or disk < self.disk_floor:
                    self.reason = f'only {available:.1f} GB of memory and {disk:.1f} GB of disk were left'
                    return self.stop()


def measured(folder):
    with (folder / 'measurements.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return None
    column = {key: [float(row[key]) for row in rows] for key in rows[0] if key.endswith('_gb')}
    return {'lowest_free_disk_gb': min(column['free_disk_gb']), 'lowest_available_memory_gb': min(column['memory_available_gb']),
            'memory_used_at_start_gb': column['memory_used_gb'][0], 'highest_memory_used_gb': max(column['memory_used_gb']),
            'highest_swap_used_gb': max(column['swap_used_gb'])}


@contextmanager
def modelanvil(args):
    """ModelAnvil as a person starts it (the server, the training service and the build runner), with its own data in ``--home``."""
    available, disk = (memory_sample()['available_bytes'] or 0) / GB, shutil.disk_usage(args.home).free / GB
    if available < args.start_memory or disk < args.free_disk:
        raise SystemExit(f'Not started: {available:.1f} GB of memory and {disk:.1f} GB of disk are free; '
                         f'{args.start_memory:g} GB of memory and {args.free_disk:g} GB of disk are asked for.')
    env = {key: value for key, value in os.environ.items() if not key.startswith(('MODELANVIL_', 'DATABASE_', 'DJANGO_', 'HF_'))}
    env.update(MODELANVIL_HOME=str(args.home), MODELANVIL_LOCAL_MODEL_DIR=str(args.model_dir), TOKENIZERS_PARALLELISM='false',
               DJANGO_SETTINGS_MODULE=args.settings)
    manage = [sys.executable, str(ROOT / 'manage.py')]
    said = [subprocess.run([*manage, command], cwd=ROOT, env=env, check=True, stdout=subprocess.PIPE, text=True).stdout for command in ('migrate', 'bootstrap_dev')]
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    with (args.home / 'service.log').open('a') as log:
        service = subprocess.Popen([*manage, 'run_local', f'127.0.0.1:{port}', '--device', args.device], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    watch = Watch(args.home, lambda: service.send_signal(signal.SIGINT), args.stop_memory, args.free_disk)
    watch.start()
    tools = Tools(f'http://127.0.0.1:{port}', re.search(r'API key active: (\S+)', said[-1]).group(1))
    try:
        until = time.monotonic() + 300
        while True:
            try:
                if not args.project:
                    tools.use(tools.call('list_projects')['items'][0]['id'])
                    args.project = tools.project['project_id']
                tools.use(args.project)
                if tools.ask('/api/v1/fine-tuning/options/')['compute']['available']:
                    break
            except OSError:
                pass
            if service.poll() is not None or time.monotonic() > until:
                raise SystemExit(f'ModelAnvil did not get ready to train. See {args.home / "service.log"}.')
            time.sleep(1)
        yield tools, watch
    except OSError:
        if not watch.reason:
            raise
        raise SystemExit(f'Stopped: {watch.reason}. The data is kept in {args.home}; run the same command again to carry on.') from None
    finally:
        watch.over.set()
        if service.poll() is None:
            service.send_signal(signal.SIGINT)
        try:
            service.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(service.pid, signal.SIGKILL)
            service.wait()


def time_check(tools, rows, spec):
    """Seconds the check before the start takes on 1,000 rows, asked three times through the app as the start screen does."""
    saved = tools.call('upload_dataset', name='Rows to time the check', content=as_csv(many(rows)), format='csv', message_column='message', answer_column='label', test_percent=0)
    took, body = [], {'dataset_revision': saved['revision']['id'], 'spec': spec}
    for _ in range(3):
        began = time.monotonic()
        seen = tools.ask('/api/v1/model-builds/examples/report/', body)
        took.append(round(time.monotonic() - began, 2))
    return {'rows': seen['split']['file_rows'], 'seconds': took, 'length_measured': seen['length_measured'], 'problems': {item['code']: item['count'] for item in seen['checks']}}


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
        f'- **Computer:** {about["chip"]}, {about["memory_gb"]} GB memory, {about["system"]}',
        *([f'- **Check before the start:** {check["rows"]} rows in {", ".join(map(str, check["seconds"]))} seconds (three times), lengths '
           f'{"counted with the tokenizer of the trained model" if check["length_measured"] else "estimated from characters"}'] if (check := record.get('check')) else []),
        *([f'- **Memory used on the whole computer:** {peak["memory_used_at_start_gb"]:.1f} GB at the start, {peak["highest_memory_used_gb"]:.1f} GB at most; at least '
           f'{peak["lowest_available_memory_gb"]:.1f} GB stayed available. Swap: {peak["highest_swap_used_gb"]:.1f} GB at most',
           f'- **Lowest free disk:** {peak["lowest_free_disk_gb"]:.1f} GB'] if (peak := record.get('measured')) else []), '',
        '| Step | State | Note |', '| --- | --- | --- |',
        *(f'| {step["id"].replace("_", " ")} | {step["state"]} | {step["note"]} |' for step in build['steps']), '',
        '## Data', '',
        f'[MASSIVE 1.0]({SOURCE}) by Amazon, English file, CC BY 4.0; its text comes from SLURP, CC BY 4.0. SHA-256 of the download: `{SHA256}`. '
        f'{PER_LABEL} different messages for each of {len(LABELS)} labels ({", ".join(LABELS)}), drawn with seed {SEED} before any training. '
        f'SHA-256 of the CSV: `{record["csv_sha256"]}`.', '',
        '## Run it again', '', '```sh', 'python scripts/own_data_build.py --model-dir MODEL_FOLDER --home NEW_FOLDER --out OUT_FOLDER', '```', '',
        'This is one run on one dataset. It shows that the path from a file to a scorecard works. It does not show how well other data will do.', '']
    return '\n'.join(lines)


def run(tools, rows, args, watch=None):
    kept = args.home / 'build.json' if args.home else None
    state = json.loads(kept.read_text(encoding='utf-8')) if kept and kept.exists() else {}
    content, began = as_csv(choose(rows)), time.monotonic()
    if state:
        build = tools.call('get_model_build', build_id=state['build_id'])
        print('Carrying on with build', build['build_id'], 'at', build['step'] + '. It can take up to 10 minutes before the step moves again.', flush=True)
    else:
        if watch:
            tools.ask('/api/v1/fine-tuning/setup/', {})
        stamp = time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())
        saved = tools.call('upload_dataset', name=f'Voice assistant requests {stamp}', content=content, format='csv',
                           message_column='message', answer_column='label', test_percent=0)
        # The job and labels are the ones ModelAnvil reads from the file; only the size of the blind test is chosen here.
        drafted = tools.ask('/api/v1/model-specs/draft/', {'description': DESCRIPTION, 'dataset_revision': saved['revision']['id']})
        found = drafted['examples']
        print('Rows:', json.dumps(found['split']), '| lengths counted:', found['length_measured'], '| problems:', {item['code']: item['count'] for item in found['checks']}, flush=True)
        spec = {**drafted['spec'], 'test_cases': TEST_CASES}
        state = {'started_at': f'{stamp} UTC', 'minutes': 0, 'check': time_check(tools, rows, spec) if watch else None}
        print('Check of 1,000 rows:', json.dumps(state['check']), flush=True)
        began = time.monotonic()
        build = tools.call('start_model_build', spec=spec, dataset_revision=saved['revision']['id'], review='skip', deploy='never')
        state['build_id'] = build['build_id']
        print('Build', build['build_id'], flush=True)
    earlier = state['minutes']
    if earlier and build['status'] == 'failed':
        build = tools.ask(f'/api/v1/model-builds/{build["build_id"]}/resume/', {})
    step = ''
    while True:
        state['minutes'] = earlier + (time.monotonic() - began) / 60
        if kept:
            kept.write_text(json.dumps(state), encoding='utf-8')
        if build['step'] != step:
            step = build['step']
            print(f'{state["minutes"]:6.1f} min  {step}', flush=True)
        if watch:
            watch.step = step
        if build['status'] in FINISHED:
            break
        time.sleep(5)
        build = tools.call('get_model_build', build_id=build['build_id'])
    record = {'started_at': state['started_at'], 'minutes': round(state['minutes'], 1), 'computer': computer(), 'csv_sha256': hashlib.sha256(content.encode()).hexdigest(),
              'check': state['check'], 'measured': measured(args.home) if watch else None, 'build': build}
    (args.out / 'result.json').write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    (args.out / 'README.md').write_text(report(record), encoding='utf-8')
    print(args.out / 'README.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model-dir', type=Path, help='folder with the base model, to start a ModelAnvil of its own')
    parser.add_argument('--home', type=Path, help='folder for the data of that ModelAnvil; the same folder carries on')
    parser.add_argument('--device', default='mps:0')
    parser.add_argument('--start-memory', type=float, default=13, help='GB of memory that must be available to start')
    parser.add_argument('--stop-memory', type=float, default=4, help='stop when fewer GB of memory are available')
    parser.add_argument('--free-disk', type=float, default=15, help='GB of disk to leave free, at the start and during the build')
    parser.add_argument('--settings', default='modelanvil.settings', help=argparse.SUPPRESS)
    parser.add_argument('--url', help='use a ModelAnvil that already runs')
    parser.add_argument('--project', default='', help='project id, when the key can use more than one')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('/tmp/massive-1.0.tar.gz'))
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if not args.prepare_only and (bool(args.url) == bool(args.model_dir) or bool(args.model_dir) != bool(args.home)):
        parser.error('Give --model-dir with --home, or --url.')
    args.out.mkdir(parents=True, exist_ok=True)
    rows = published(fetch(args.cache))
    if args.prepare_only:
        (args.out / 'examples.csv').write_text(as_csv(choose(rows)), encoding='utf-8')
        return print(args.out / 'examples.csv')
    if args.url:
        tools = Tools(args.url, os.environ['MODELANVIL_API_KEY'], args.project)
        if not args.project:
            projects = tools.call('list_projects')['items']
            if len(projects) != 1:
                raise SystemExit('Choose a project with --project: ' + ', '.join(f'{item["id"]} ({item["name"]})' for item in projects))
            tools.use(projects[0]['id'])
        return run(tools, rows, args)
    args.home, args.model_dir = args.home.resolve(), args.model_dir.resolve()
    args.home.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so the ModelAnvil it started is stopped too
    with modelanvil(args) as (tools, watch):
        run(tools, rows, args, watch)


if __name__ == '__main__':
    main()
