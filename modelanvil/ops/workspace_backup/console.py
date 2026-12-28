"""Password and progress handling shared by the backup commands."""
from __future__ import annotations

import getpass
import sys
import time

from django.core.management.base import CommandError

from modelanvil.ops.workspace_backup import BackupError

FAILED, PASSWORD, STOPPED = 1, 3, 130
EXIT_CODES = ('Exit codes: 0 done; 1 stopped, with the reason; 2 wrong arguments; 3 the password is wrong or missing; '
              '130 stopped with Ctrl-C.')


def add_password_arguments(parser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--password', action='store_true', help='Ask for the backup password. It is never saved or logged.')
    group.add_argument('--password-stdin', action='store_true', help='Read the backup password from the first line of standard input.')


def read_password(options, *, new: bool = False) -> str | None:
    if options['password_stdin']:
        password = sys.stdin.readline().rstrip('\r\n')
    elif options['password']:
        password = getpass.getpass('Backup password: ')
        if new and getpass.getpass('Type it again: ') != password:
            raise CommandError('The two passwords differ. Nothing was written.', returncode=PASSWORD)
    else:
        return None
    if not password:
        raise CommandError('The backup password is empty.', returncode=PASSWORD)
    return password


def size(count: int) -> str:
    return f'{count / 1e9:.2f} GB' if count >= 1e9 else f'{count / 1e6:.1f} MB'


class Progress:
    """One line on standard error for each few percent, so a log stays readable."""

    def __init__(self, stream, quiet: bool = False):
        self.stream, self.quiet, self.stage, self.percent, self.at = stream, quiet, '', -1, 0.0

    def __call__(self, stage: str, done: int, total: int) -> None:
        if self.quiet or stage == 'done':
            return
        if stage != self.stage:
            self.stage, self.percent = stage, -1
            if stage == 'check':
                self.stream.write('Reading older stored files again, once a month…')
            if not total:
                self.stream.write({'database': 'Copying the database…', 'finish': 'Upgrading the copy and stopping what was running…'}.get(stage, f'{stage}…'))
        percent = done * 100 // total if total else -1
        if percent > self.percent and (percent == 100 or percent >= self.percent + 5 or time.monotonic() - self.at > 30):
            self.percent, self.at = percent, time.monotonic()
            self.stream.write(f'{percent}%  {size(done)} of {size(total)}')


def failure(error: BackupError) -> CommandError:
    from modelanvil.ops.workspace_backup import BackupCancelled, WrongPassword
    code = PASSWORD if isinstance(error, WrongPassword) else STOPPED if isinstance(error, BackupCancelled) else FAILED
    return CommandError(str(error), returncode=code)
