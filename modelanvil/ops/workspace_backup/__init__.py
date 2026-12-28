"""Full workspace backups: everything a person made, in one folder they choose.

``crypto``  the encrypted file format and the password handling
``store``   the backup folder: stored files by hash, one folder per backup
``create``  copies the live workspace into the store
``check``   reads a backup back and refuses it when anything is wrong
``restore`` builds a new workspace from a backup and switches to it

The format is described in docs/engineering/workspace-backup.md. This is not
``modelanvil.ops.workspace_archive``, which moves labeling data between servers
without secrets.
"""
from __future__ import annotations


class BackupError(Exception):
    """A backup or restore stopped, with a reason a person can act on."""


class BackupCancelled(BackupError):
    """The person stopped it."""


class WrongPassword(BackupError):
    pass
