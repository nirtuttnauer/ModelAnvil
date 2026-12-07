#!/usr/bin/env python3
"""Launch an installed desktop app (Linux, under Xvfb in CI) and check it really starts.

    xvfb-run -a python3 desktop/scripts/launch_installed.py /usr/bin/modelanvil-desktop

Waits for the shell to start its bundled backend, checks that the backend
serves the web app and the signed-in API, optionally saves a screenshot of the
screen, then quits the app and checks that the backend stopped with it.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

DATA = Path.home() / '.local' / 'share' / 'com.modelanvil.desktop'
READY = re.compile(r'\[desktop\] backend ready at (http://127\.0\.0\.1:\d+/)')


def logs() -> list[Path]:
    return [path for path in Path.home().rglob('backend.log') if 'com.modelanvil.desktop' in str(path)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('binary', type=Path)
    parser.add_argument('--screenshot', type=Path)
    args = parser.parse_args()

    shutil.rmtree(DATA, ignore_errors=True)
    app = subprocess.Popen([str(args.binary)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    started, url = time.monotonic(), None
    while url is None:
        if app.poll() is not None:
            raise SystemExit(f'The app exited with {app.returncode}:\n{app.stdout.read().decode(errors="replace")}')
        if time.monotonic() - started > 240:
            app.kill()
            raise SystemExit('The app did not start its backend within 240 seconds:\n' + '\n'.join(p.read_text() for p in logs()))
        for log in logs():
            if match := READY.search(log.read_text(errors='replace')):
                url = match.group(1)
        time.sleep(1)
    print(f'Installed app started its backend after {time.monotonic() - started:.1f} s at {url}')

    token = (DATA / 'desktop-key').read_text().strip()
    with urllib.request.urlopen(url, timeout=30) as response:
        assert response.status == 200 and b'<div id="root">' in response.read()
    request = urllib.request.Request(url + 'api/v1/accounts/access/', headers={'Authorization': f'Bearer {token}'})
    with urllib.request.urlopen(request, timeout=30) as response:
        assert json.load(response)['role'] == 'owner'
    print('It serves the web app and its owner key works.')

    if args.screenshot and shutil.which('import'):
        time.sleep(8)  # Let the window load and render the workspace.
        subprocess.run(['import', '-window', 'root', str(args.screenshot)], check=False)

    backend = [line.split()[0] for line in subprocess.run(['pgrep', '-af', 'modelanvil.desktop'], capture_output=True, text=True).stdout.splitlines()
               if '--data-dir' in line]
    app.send_signal(signal.SIGTERM)
    app.wait(30)
    deadline = time.monotonic() + 20
    while any(Path(f'/proc/{pid}').exists() for pid in backend) and time.monotonic() < deadline:
        time.sleep(0.5)
    assert not any(Path(f'/proc/{pid}').exists() for pid in backend), 'The backend kept running after the app quit.'
    print('Quitting the app stopped its backend.')


if __name__ == '__main__':
    main()
