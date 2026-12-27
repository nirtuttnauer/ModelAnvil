"""The optional training runtime (PyTorch and friends) for the desktop app.

The installer carries only the core backend. Training on the GPU needs
requirements.gpu.txt, which is large and platform specific, so the desktop app
installs it on request into ``<data folder>/runtime/<python tag>`` with the
bundled interpreter's pip, and adds that folder to ``sys.path`` (after the
bundled packages, which keep priority for shared dependencies).

Only one install runs at a time. Progress goes to ``runtime/install.json`` and
the pip output to ``runtime/install.log``.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from django.conf import settings

ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = ROOT / 'requirements.gpu.txt'
_lock = threading.Lock()
_listeners: list = []


def _home() -> Path:
    return Path(settings.MODELANVIL_HOME)


def runtime_dir(home: Path | None = None) -> Path:
    tag = f'py{sys.version_info.major}{sys.version_info.minor}-{sys.platform}-{platform.machine().lower()}'
    return (home or _home()) / 'runtime' / tag


def activate(home: Path) -> None:
    """Make an installed runtime importable here and in child processes."""
    target = runtime_dir(home)
    if not (target / '.complete').is_file():
        return
    if str(target) not in sys.path:
        sys.path.append(str(target))
    paths = [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p]
    if str(target) not in paths:
        os.environ['PYTHONPATH'] = os.pathsep.join([*paths, str(target)])


def training_device() -> str | None:
    """The GPU the managed training service uses here, or None where it can't train. ``platform_support`` says whether
    the app offers to set it up.

    MODELANVIL_DESKTOP_TRAINING_DEVICE overrides it (a device such as cuda:1, or "off").
    """
    override = os.environ.get('MODELANVIL_DESKTOP_TRAINING_DEVICE')
    if override:
        return None if override == 'off' else override
    if sys.platform == 'darwin' and platform.machine().lower() == 'arm64':
        return 'mps:0'
    if sys.platform.startswith('linux') and platform.machine().lower() in ('x86_64', 'amd64') and shutil.which('nvidia-smi'):
        return 'cuda:0'
    if sys.platform == 'win32' and platform.machine().lower() in ('amd64', 'x86_64') and shutil.which('nvidia-smi'):
        return 'cuda:0'
    return None


READY, BEING_TESTED, NOT_SUPPORTED = 'ready', 'being_tested', 'not_supported'
STILL_WORKS = 'You can still chat with small models, label data, and connect a server that trains.'


def _override() -> str:
    value = os.environ.get('MODELANVIL_DESKTOP_TRAINING_DEVICE') or ''
    return '' if value == 'off' else value


def untested() -> bool:
    """Whether someone deliberately chose a training device on which no complete build has been recorded."""
    return bool(_override()) and not _override().startswith('mps')


def platform_support() -> tuple[str, str]:
    """``(level, what to tell the person)``. Only computers on which a complete build is recorded are 'ready'.

    Apple GPUs are. NVIDIA GPUs are 'being_tested' until their builds are recorded; testers set
    MODELANVIL_DESKTOP_TRAINING_DEVICE to use one anyway, and it is labelled untested. AMD and Intel GPUs are not offered.
    """
    device = training_device()
    if untested():
        return READY, f'Untested: training on {device} was turned on by hand, and no complete build on it is recorded. The download can be about 3 GB.'
    if device and device.startswith('mps'):
        return READY, 'Trains on your Mac\'s GPU. The download is about 300 MB.'
    if device:
        return BEING_TESTED, f'NVIDIA training is being tested and is not ready yet. {STILL_WORKS}'
    if os.environ.get('MODELANVIL_DESKTOP_TRAINING_DEVICE') == 'off':
        return NOT_SUPPORTED, 'Training on this computer is turned off.'
    return NOT_SUPPORTED, f'Training on this computer is not supported. It needs a Mac with Apple silicon. {STILL_WORKS}'


def _state_file() -> Path:
    return _home() / 'runtime' / 'install.json'


def _write_state(**state) -> None:
    path = _state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps({**state, 'updated_at': time.time()}))
    os.replace(temporary, path)


def status() -> dict:
    support, detail = platform_support()
    installed = (runtime_dir() / '.complete').is_file()
    try:
        recorded = json.loads(_state_file().read_text())
    except (FileNotFoundError, ValueError):
        recorded = {}
    state = 'installed' if installed else recorded.get('state', 'missing')
    if state == 'installing' and not _lock.locked():
        # The app quit during an install; it can be started again.
        state = 'failed'
        recorded['error'] = 'The install was interrupted. Start it again.'
    return {'support': support, 'supported': support == READY, 'untested': untested(), 'state': state, 'detail': detail,
            'error': recorded.get('error') if state == 'failed' else None,
            'restart_required': installed and str(runtime_dir()) not in sys.path}


def on_installed(callback) -> None:
    """Called after a successful install (the desktop backend restarts its training service)."""
    _listeners.append(callback)


# PyPI's Windows torch wheels are CPU-only; PyTorch publishes CUDA builds on its
# own index. CUDA 12.6 works with the widest range of NVIDIA drivers.
WINDOWS_TORCH_INDEX = 'https://download.pytorch.org/whl/cu126'


def _pip_command(target: Path) -> list[str]:
    command = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-cache-dir',
               '--only-binary=:all:', '--no-warn-script-location', '--upgrade', '--target', str(target),
               '-r', str(REQUIREMENTS)]
    if sys.platform == 'win32':
        # torch comes from PyTorch's index; everything else still resolves from PyPI.
        command += ['--extra-index-url', os.environ.get('MODELANVIL_DESKTOP_TORCH_INDEX') or WINDOWS_TORCH_INDEX]
    return command


def start_install() -> dict:
    from modelanvil.core.privacy import refuse_when_offline
    refuse_when_offline('The training runtime download')
    support, detail = platform_support()
    if support != READY:
        raise ValueError(detail)
    if not _lock.acquire(blocking=False):
        return status()
    target = runtime_dir()

    def run() -> None:
        try:
            _write_state(state='installing')
            target.mkdir(parents=True, exist_ok=True)
            (target / '.complete').unlink(missing_ok=True)
            log = _home() / 'runtime' / 'install.log'
            with log.open('w', encoding='utf-8') as output:
                result = subprocess.run(_pip_command(target), stdin=subprocess.DEVNULL, stdout=output,
                                        stderr=subprocess.STDOUT, cwd=str(target),
                                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if result.returncode != 0:
                _write_state(state='failed', error=f'The download or install failed. Details are in {log}.')
                return
            (target / '.complete').write_text(REQUIREMENTS.read_text())
            _write_state(state='installed')
            activate(_home())
            for callback in list(_listeners):
                callback()
        except Exception as error:  # Reported to the window; the traceback stays in the backend log.
            _write_state(state='failed', error=f'The install could not start: {type(error).__name__}.')
            raise
        finally:
            _lock.release()

    _write_state(state='installing')
    threading.Thread(target=run, name='training-runtime-install', daemon=True).start()
    return status()
