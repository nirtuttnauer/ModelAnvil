"""Loading a model copies its verified files into a temporary folder first, so a nearly full disk fails there.

These helpers make that failure say what it is (and how much room is needed) instead of looking like a broken
or missing model file.
"""
from __future__ import annotations

import errno
import shutil
from pathlib import Path

FULL = {errno.ENOSPC, getattr(errno, 'EDQUOT', errno.ENOSPC)}


def message(needed: int, folder) -> str:
    return (f'Not enough free disk space to load the model: it needs about {needed / 1e9:.1f} GB in a temporary folder '
            f'({Path(folder).parent}). Free up space and try again.')


def require(needed: int, folder) -> None:
    """Refuse before copying when the files cannot fit."""
    if shutil.disk_usage(folder).free < needed:
        raise ValueError(message(needed, folder))


def is_full(exc: OSError) -> bool:
    return exc.errno in FULL
