#!/usr/bin/env python3
"""Stage the backend that the desktop installers carry, in desktop/build/backend/.

    python/   a relocatable CPython 3.12 from python-build-standalone, with
              requirements.txt and requirements.desktop.txt installed into it
    app/      the backend source (modelanvil/, catalog/, contracts/, ...) and web/dist

The installer then needs no Python, Node or Docker on the user's computer.
Run it on each target platform (CI does), after building the web app:

    (cd web && npm ci && npm run build)
    python3 desktop/scripts/prepare_backend.py

--python-archive uses an already downloaded python-build-standalone
"install_only" archive instead of downloading one from GitHub.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'desktop' / 'build' / 'backend'
PYTHON_MINOR = '3.12'
RELEASES = 'https://api.github.com/repos/astral-sh/python-build-standalone/releases'

# Everything the running backend reads from the checkout. Paths are relative to the repo root.
APP_PATHS = [
    'manage.py', 'LICENSE', 'modelanvil', 'catalog', 'contracts', 'scripts', 'playbooks',
    # Runtimes fingerprint their optional requirement files.
    'requirements*.txt',
    # Reference reports that runtime modules load for their envelopes.
    'docs/engineering/supported-capabilities.json',
    'docs/engineering/verification/anvil-020-2026-11-12',
    'docs/engineering/verification/anvil-021-cpu-character-eval',
    'docs/engineering/verification/sequence-envelope-2026-10-28',
]
# Installed files the backend never loads: build headers and Cython sources,
# package test suites, Arrow Flight (RPC), pip itself, and the PostgreSQL client
# libraries (the desktop app uses SQLite; linuxdeploy also can't resolve them
# for the AppImage).
SITE_PRUNE = ['psycopg_binary', 'psycopg_binary.libs', 'psycopg_binary-*.dist-info', 'pyarrow/include', 'pyarrow/src', 'pyarrow/tests', 'pyarrow/*flight*', 'pyarrow/**/*.pxd',
              'pyarrow/**/*.pyx', 'numpy/*/tests', 'numpy/tests', 'pip', 'pip-*.dist-info']
# Parts of the standard library a server never imports.
STDLIB_PRUNE = ['test', 'idlelib', 'tkinter', 'turtledemo', 'ensurepip', 'lib2to3']


def host_triple() -> str:
    machine = platform.machine().lower()
    arch = {'x86_64': 'x86_64', 'amd64': 'x86_64', 'arm64': 'aarch64', 'aarch64': 'aarch64'}.get(machine)
    if arch is None:
        raise SystemExit(f'Unsupported CPU architecture: {machine}')
    if sys.platform == 'darwin':
        return f'{arch}-apple-darwin'
    if sys.platform == 'win32':
        return f'{arch}-pc-windows-msvc'
    return f'{arch}-unknown-linux-gnu'


def github_json(url: str):
    request = urllib.request.Request(url, headers={'Accept': 'application/vnd.github+json', 'User-Agent': 'modelanvil-desktop-build'})
    token = os.environ.get('GITHUB_TOKEN') or os.environ.get('GH_TOKEN')
    if token:
        request.add_header('Authorization', f'Bearer {token}')
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def find_runtime(triple: str, release: str | None) -> tuple[str, str, str | None]:
    """Return (asset name, download URL, sha256 or None) for the newest 3.12 build of the release."""
    data = github_json(f'{RELEASES}/tags/{release}' if release else f'{RELEASES}/latest')
    pattern = re.compile(rf'cpython-{re.escape(PYTHON_MINOR)}\.(\d+)\+\d+-{re.escape(triple)}-install_only_stripped\.tar\.gz')
    matches = [(int(m.group(1)), asset) for asset in data['assets'] if (m := pattern.fullmatch(asset['name']))]
    if not matches:
        raise SystemExit(f'No CPython {PYTHON_MINOR} build for {triple} in python-build-standalone {data["tag_name"]}.')
    _, asset = max(matches, key=lambda item: item[0])
    digest = (asset.get('digest') or '').removeprefix('sha256:') or None
    return asset['name'], asset['browser_download_url'], digest


def download(url: str, target: Path, expected_sha256: str | None) -> None:
    print(f'Downloading {url}', flush=True)
    sha = hashlib.sha256()
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'modelanvil-desktop-build'}), timeout=300) as response, target.open('wb') as handle:
        while chunk := response.read(1 << 20):
            sha.update(chunk)
            handle.write(chunk)
    if expected_sha256 and sha.hexdigest() != expected_sha256:
        raise SystemExit(f'Checksum mismatch for {url}: expected {expected_sha256}, got {sha.hexdigest()}')


def extract_runtime(archive: Path) -> Path:
    with tarfile.open(archive) as tar:
        tar.extractall(OUT, filter='data')
    python_dir = OUT / 'python'
    if not python_dir.is_dir():
        raise SystemExit(f'{archive.name} is not a python-build-standalone "install_only" archive.')
    return python_dir


def interpreter(python_dir: Path) -> Path:
    return python_dir / 'python.exe' if sys.platform == 'win32' else python_dir / 'bin' / 'python3'


def stdlib_dir(python_dir: Path) -> Path:
    return python_dir / 'Lib' if sys.platform == 'win32' else python_dir / 'lib' / f'python{PYTHON_MINOR}'


def copy_app(app_dir: Path) -> None:
    sources = [path for pattern in APP_PATHS for path in sorted(REPO.glob(pattern))]
    missing = [pattern for pattern in APP_PATHS if not any(REPO.glob(pattern))]
    if missing:
        raise SystemExit(f'Missing backend files: {", ".join(missing)}')
    for source in sources:
        target = app_dir / source.relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.DS_Store'))
        else:
            shutil.copy2(source, target)
    dist = REPO / 'web' / 'dist'
    if not (dist / 'index.html').is_file():
        raise SystemExit('Build the web app first: (cd web && npm ci && npm run build)')
    shutil.copytree(dist, app_dir / 'web' / 'dist')
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = 'unversioned'
    # The staged copy has no .git; modelanvil.desktop reports this revision instead.
    (app_dir / 'BUILD_REVISION').write_text(revision + '\n')


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--target', default=None, help='python-build-standalone target triple. Defaults to this computer.')
    parser.add_argument('--pbs-release', default=os.environ.get('MODELANVIL_PBS_RELEASE'), help='python-build-standalone release tag. Defaults to the latest.')
    parser.add_argument('--python-archive', type=Path, help='Use this install_only archive instead of downloading one.')
    args = parser.parse_args(argv)
    triple = args.target or host_triple()

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    source = {'target': triple}
    if args.python_archive:
        python_dir = extract_runtime(args.python_archive)
        source['archive'] = args.python_archive.name
    else:
        name, url, digest = find_runtime(triple, args.pbs_release)
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / name
            download(url, archive, digest)
            python_dir = extract_runtime(archive)
        source.update(archive=name, url=url, sha256=digest)

    python = interpreter(python_dir)
    for name in STDLIB_PRUNE:
        shutil.rmtree(stdlib_dir(python_dir) / name, ignore_errors=True)
    # Tcl/Tk only serves tkinter, which is pruned above.
    for tcl in [python_dir / 'tcl', *(python_dir / 'lib').glob('tcl*'), *(python_dir / 'lib').glob('tk*'), *(python_dir / 'lib').glob('itcl*')]:
        shutil.rmtree(tcl, ignore_errors=True)
    subprocess.check_call([str(python), '-m', 'pip', 'install', '--disable-pip-version-check', '--no-cache-dir',
                           '--only-binary=:all:', '--no-warn-script-location', '-r', str(REPO / 'requirements.txt'), '-r', str(REPO / 'requirements.desktop.txt')])

    site = stdlib_dir(python_dir) / 'site-packages'
    for pattern in SITE_PRUNE:
        for path in site.glob(pattern):
            shutil.rmtree(path) if path.is_dir() else path.unlink()

    app_dir = OUT / 'app'
    copy_app(app_dir)
    # The bundle is read-only once installed, so compile bytecode now for a fast first start.
    # Third-party packages can ship deliberately invalid files (test fixtures), so
    # only the backend's own code must compile cleanly.
    subprocess.call([str(python), '-m', 'compileall', '-q', '-j', '0', str(stdlib_dir(python_dir))])
    subprocess.check_call([str(python), '-m', 'compileall', '-q', '-j', '0', str(app_dir)])
    # A quick import check catches a missing wheel before it reaches an installer.
    subprocess.check_call([str(python), '-s', '-c', 'import django, rest_framework, waitress, whitenoise, numpy, pyarrow, tokenizers'],
                          env={**os.environ, 'PYTHONPATH': str(app_dir)})
    version = subprocess.check_output([str(python), '-c', 'import platform; print(platform.python_version())'], text=True).strip()
    (OUT / 'manifest.json').write_text(json.dumps({'python': version, **source}, indent=2) + '\n')
    size = sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())
    print(f'Staged the backend for {triple} (Python {version}, {size / 1e6:.0f} MB) in {OUT}')


if __name__ == '__main__':
    main()
