"""Start the desktop app's backend with made-up work in it, for the Playwright backup journey.

    python scripts/e2e_desktop.py --data-dir <new folder> --port <free port>

The first start fills the folder (scripts/upgrade_sample.py) and makes the desktop's person its owner. Then the real
launcher, modelanvil.desktop, takes over this process and prints its ready line. The test plays the part of the
desktop shell: it answers folder windows and starts this again when a restart is asked for.
"""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--port', required=True)
    options = parser.parse_args()
    data = options.data_dir.resolve()
    os.environ.update(MODELANVIL_OFFLINE='1', MODELANVIL_DESKTOP_TRAINING_DEVICE='off', LOG_LEVEL='WARNING')
    os.environ.pop('DJANGO_SECRET_KEY', None)
    if not (data / 'modelanvil.db').exists():
        import subprocess

        from scripts import upgrade_sample
        data.mkdir(parents=True, exist_ok=True)
        upgrade_sample.build(ROOT, data, steps=20)
        subprocess.run([sys.executable, 'manage.py', 'shell', '-v0', '-c',
                        'from modelanvil.ops.workspace_backup.settle import adopt_for_desktop; adopt_for_desktop(); '
                        'from modelanvil.identity.models import Tenant; Tenant.objects.update(name="Night shop")'],
                       cwd=ROOT, env={**os.environ, 'MODELANVIL_HOME': str(data)}, check=True)
    os.chdir(ROOT)
    os.execv(sys.executable, [sys.executable, '-m', 'modelanvil.desktop', '--data-dir', str(data), '--port', options.port])


if __name__ == '__main__':
    main()
