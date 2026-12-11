"""The two-computer test: does training on another computer at home save wall-clock time?

Run this on the computer you work on, with helper mode running on the other one. It runs, in order:

  1. Preflight: both computers' devices, memory and ModelAnvil versions (refuses a version mismatch).
  2. Train on the helper (phase A): the same LoRA run on this computer and on the helper, through the
     app's own API (scripts/home_training_check.py). Reports wall-clock time for each, bytes sent, and
     whether the weights are identical.
  3. Optional, with --federated: split the data between the two computers and merge their adapters
     (phase C, scripts/federated_lora_check.py), against one computer training on all of it.

It writes <work dir>/report.md and results.json, ready to copy into docs/engineering/verification/.

On the helper computer (same ModelAnvil commit):
    MODELANVIL_EXPERIMENTAL_HOME_TRAINING=1 MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=1 python manage.py run_home_helper
On this computer:
    python scripts/two_computer_check.py --helper 192.168.1.20:47870 --model <model dir | hf:HuggingFaceTB/SmolLM2-135M-Instruct> \\
        --work /tmp/two-computers [--steps 200] [--federated]
The pairing code shown by the helper is asked for when needed (each code works once).
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
parser.add_argument('--helper', required=True, help='address:port of helper mode on the other computer')
parser.add_argument('--model', required=True, help='a Hugging Face model directory, or hf:<repo id> to download one')
parser.add_argument('--work', required=True, help='a new, empty folder for this test')
parser.add_argument('--steps', type=int, default=200)
parser.add_argument('--federated', action='store_true', help='also run the split-and-merge comparison')
parser.add_argument('--code', help='pairing code for step 2 (asked for if missing)')
args = parser.parse_args()
WORK = Path(args.work).resolve()
if WORK.exists() and any(WORK.iterdir()):
    raise SystemExit('Use a new, empty work folder.')
WORK.mkdir(parents=True, exist_ok=True)
ADDRESS, PORT = args.helper.rsplit(':', 1)
FLAGS = {'MODELANVIL_EXPERIMENTAL_HOME_TRAINING': '1', 'MODELANVIL_EXPERIMENTAL_SCALE_TRAINING': '1',
         'MODELANVIL_EXPERIMENTAL_FEDERATED_ADAPTERS': '1'}


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


def ask_code(purpose):
    return input(f'Type the pairing code the other computer shows now ({purpose}): ').strip()


def model_dir():
    if not args.model.startswith('hf:'):
        path = Path(args.model).expanduser().resolve()
        if not (path / 'config.json').exists():
            raise SystemExit(f'{path} is not a Hugging Face model folder (no config.json).')
        return path
    from huggingface_hub import snapshot_download
    repo = args.model[3:]
    log(f'Downloading {repo}')
    return Path(snapshot_download(repo, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja'],
                                  local_dir=str(WORK / 'model')))


def this_computer():
    sys.path.insert(0, str(REPO))
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'modelanvil.settings')
    os.environ.setdefault('MODELANVIL_HOME', str(WORK / 'preflight-home'))
    (WORK / 'preflight-home').mkdir(exist_ok=True)
    import django
    django.setup()
    from modelanvil.compute import home_helper, home_protocol
    probe = home_helper.default_probe()
    return {'platform': platform.platform(terse=True), 'python': platform.python_version(), 'observed': probe.get('observed'),
            'packages': probe.get('packages'), 'memory_bytes': probe.get('memory_bytes'), 'trainer_digest': home_protocol.trainer_digest()}


def helper_hello():
    """Helper mode's public hello (name and protocol). Pairing later checks its certificate against the code."""
    import http.client
    import ssl
    context = ssl.create_default_context()
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE  # nothing secret is sent on this request
    link = http.client.HTTPSConnection(ADDRESS, int(PORT), timeout=10, context=context)
    try:
        link.request('GET', '/v1/hello')
        return json.loads(link.getresponse().read())
    finally:
        link.close()


def run(command, log_name):
    log('$ ' + ' '.join(str(c) for c in command))
    with (WORK / log_name).open('w') as stream:
        process = subprocess.run(command, cwd=str(REPO), env={**os.environ, **FLAGS}, stdout=stream, stderr=subprocess.STDOUT)
    log(f'{log_name}: exit {process.returncode}')
    return process.returncode


def gib(value):
    return f'{value / 1024 ** 3:.1f} GiB' if value else 'unknown'


def device_line(observed):
    device = (observed or {}).get('device') or {}
    return f"{device.get('name') or device.get('id') or 'no device'} ({device.get('backend', '?')})"


if __name__ == '__main__':
    report = {'started_at': time.strftime('%Y-%m-%d %H:%M:%S %Z'), 'steps': args.steps, 'model': args.model}
    log('Preflight')
    report['this_computer'] = this_computer()
    try:
        report['helper_hello'] = helper_hello()
    except OSError as exc:
        raise SystemExit(f'Cannot reach helper mode at {args.helper}: {exc}. Is it running, and are both computers on the same network?')
    log(f"This computer: {device_line(report['this_computer']['observed'])}, {gib(report['this_computer']['memory_bytes'])}")
    log(f"Helper: {report['helper_hello'].get('name')} (protocol {report['helper_hello'].get('protocol')})")
    MODEL = model_dir()
    report['model_dir'] = str(MODEL)

    log('Step 2: the same run here and on the helper')
    code = args.code or ask_code('training comparison')
    status = run([sys.executable, 'scripts/home_training_check.py', str(MODEL), str(WORK / 'phase-a'), str(args.steps),
                  '--helper', args.helper, '--code', code], 'phase-a.log')
    phase_a = json.loads((WORK / 'phase-a' / 'results.json').read_text()) if (WORK / 'phase-a' / 'results.json').exists() else {}
    report['phase_a'] = {'exit': status, **phase_a}

    if args.federated:
        log('Step 3: split the data between both computers and merge')
        code = ask_code('federated comparison')
        steps = max(20, args.steps - args.steps % 4)
        status = run([sys.executable, 'scripts/federated_lora_check.py', str(MODEL), str(WORK / 'phase-c'), '--steps', str(steps),
                      '--devices', '2', '--rounds', '4', '--methods', 'svd', '--helper', f'{args.helper}:{code}'], 'phase-c.log')
        phase_c = json.loads((WORK / 'phase-c' / 'results.json').read_text()) if (WORK / 'phase-c' / 'results.json').exists() else {}
        report['phase_c'] = {'exit': status, **phase_c}

    (WORK / 'results.json').write_text(json.dumps(report, indent=2, default=str))
    here, there = report['phase_a'].get('this_computer') or {}, report['phase_a'].get('helper_run') or {}
    helper = report['phase_a'].get('helper') or {}
    lines = [f"# Two-computer training check ({report['started_at']})", '',
             f"Model: {args.model}, {args.steps} LoRA steps.", '',
             '| | This computer | Helper |', '|---|---|---|',
             f"| Device | {device_line(report['this_computer']['observed'])} | {helper.get('device', '?')} ({helper.get('backend', '?')}) |",
             f"| Memory | {gib(report['this_computer']['memory_bytes'])} | {gib(helper.get('memory_bytes'))} |",
             f"| Wall-clock | {here.get('wall_seconds', '?')} s | {there.get('wall_seconds', '?')} s |",
             f"| Status | {here.get('status', '?')} | {there.get('status', '?')} |", '',
             f"Sent to the helper: {(there.get('transfer') or {}).get('bytes_sent', '?')} bytes in {(there.get('transfer') or {}).get('upload_seconds', '?')} s (files the helper already had from an earlier run are not sent again). Identical weights: {report['phase_a'].get('identical_weights')}. "
             f"Identical losses: {report['phase_a'].get('identical_losses')}."]
    if here.get('wall_seconds') and there.get('wall_seconds'):
        lines.append(f"Speed-up from training on the helper: {here['wall_seconds'] / there['wall_seconds']:.2f}x.")
    if 'phase_c' in report and report['phase_c'].get('central'):
        c = report['phase_c']
        lines += ['', '## Split between both computers', '', f"Central (one computer, all data): {c['central']['accuracy']}% in {c['central']['wall_seconds']} s.", '']
        for row in c.get('runs', []):
            lines.append(f"- {row['split']}, {row['budget']}: {row['accuracy']}% ({-row['gap_points']:+.2f} points against one computer), "
                         f"{row['wall_seconds']} s")
    (WORK / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    log(f'Wrote {WORK / "report.md"}')
