"""Where an installation's secret comes from, and which values can never be one.

A value printed in this repository is known to everyone, so it protects nothing.
``PUBLIC_DEFAULTS`` is the one list of them: settings, production settings, the
deploy check and every store of saved credentials refuse the values on it. When
an example or a Compose file gains a new default, add it here;
``modelanvil/core/test_installation_secrets.py`` fails until you do.

This module is imported while settings load, so it must not import Django models
or read ``django.conf.settings`` at import time.
"""
from __future__ import annotations

import os
import secrets
import sys
import time
from pathlib import Path

from django.core.exceptions import ImproperlyConfigured

PUBLIC_DEFAULTS = frozenset({
    'insecure-development-key-change-me-in-production',
    'local-only-change-before-deploy',
    'change-me-in-production-secure-random-token',
    'local-dev-only',
    'modelanvil_secret',
    # Throwaway service containers in CI and the isolated checks.
    'modelanvil',
    'guest',
    'any',
})
SECRET_FILE = 'secret-key'
NEW_SECRET = "python3 -c 'import secrets; print(secrets.token_urlsafe(50))'"
#: Commands that sign nothing that must be read again. They also run while an image is built, and a secret written
#: then would be shared by everyone who has the image.
NEEDS_NO_LASTING_SECRET = frozenset({'test', 'check', 'collectstatic', 'makemigrations', 'compilemessages'})


def is_public_default(value: str) -> bool:
    return value.strip().strip('\'"') in PUBLIC_DEFAULTS


def refuse_public_default(name: str, value: str) -> str:
    """``value``, or a startup error that says how to replace it."""
    if value and is_public_default(value):
        raise ImproperlyConfigured(
            f'{name} is an example value from the ModelAnvil source code, so it protects nothing (modelanvil.E001). '
            f'Set {name} to a value of your own, for example from: {NEW_SECRET} . If this installation already ran with '
            'the example value, then run "python manage.py replace_example_secret" once: it keeps saved connections working.')
    return value


def load_secret_files(environment, names) -> None:
    """Fill ``NAME`` from the file ``NAME_FILE`` points to, the way container secrets are mounted. A set ``NAME`` wins."""
    for name in names:
        path = environment.get(f'{name}_FILE', '').strip()
        if not path or environment.get(name):
            continue
        try:
            value = Path(path).read_text(encoding='utf-8').strip()
        except OSError as exc:
            raise ImproperlyConfigured(f'{name}_FILE points to {path}, which could not be read ({type(exc).__name__}).') from None
        if not value:
            raise ImproperlyConfigured(f'{name}_FILE points to {path}, which is empty.')
        environment[name] = value


def read_or_create(path: Path) -> str:
    """The secret kept in ``path``, made on first use and readable only by its owner."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as file:
            file.write(secrets.token_urlsafe(50))
    except FileExistsError:
        pass
    for _ in range(40):  # another process may be writing it at this moment
        value = path.read_text().strip()
        if value:
            return value
        time.sleep(0.05)
    raise ValueError(f'The file that holds this installation\'s secret is empty: {path}')


def django_secret(environment, *, home: Path, debug: bool, command: str) -> str:
    """The Django secret: the operator's own, or one made for this local installation on first start."""
    configured = environment.get('DJANGO_SECRET_KEY', '')
    if configured.strip():
        return refuse_public_default('DJANGO_SECRET_KEY', configured)
    if command == 'test':
        # Subprocesses started by the tests share the run's secret.
        environment['DJANGO_SECRET_KEY'] = secrets.token_urlsafe(50)
        return environment['DJANGO_SECRET_KEY']
    if not debug:
        raise ImproperlyConfigured(
            'DJANGO_SECRET_KEY is required while DJANGO_DEBUG is off (modelanvil.E001). '
            f'Set it to a value of your own, for example from: {NEW_SECRET}')
    if command in NEEDS_NO_LASTING_SECRET:
        return secrets.token_urlsafe(50)
    path = home / SECRET_FILE
    try:
        from modelanvil.core import installation_keys
        installation_keys.prepare(home)
        if not path.exists() and (home / 'modelanvil.db').exists():
            print(f'ModelAnvil made a private secret for this installation in {path}. Connections saved before today need one step: '
                  'python manage.py replace_example_secret', file=sys.stderr)
        return read_or_create(path)
    except (OSError, ValueError) as exc:
        raise ImproperlyConfigured(
            f'ModelAnvil keeps this installation\'s secret in {path}, which it could not read or create '
            f'({type(exc).__name__}). Fix that file, or set DJANGO_SECRET_KEY.') from None


def sealing_material() -> str:
    """What saved credentials are encrypted with. Never a value from this repository."""
    from django.conf import settings

    from modelanvil.core import installation_keys
    value = settings.MODELANVIL_SECRETS_KEY or installation_keys.read().get('connections') or settings.SECRET_KEY
    if is_public_default(value):
        raise ValueError('Credentials cannot be saved while this installation uses an example secret. '
                         'Set DJANGO_SECRET_KEY to a value of your own first.')
    return value
