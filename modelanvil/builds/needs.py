"""What a build needs from this computer: disk, memory and a teacher that answers, checked before it starts.

A build runs for hours. One that cannot finish should be refused at once with the fix, not stop in the night.

Disk is worked out from the sizes of the stored files. A step uses the most disk while it runs, because every model
load writes a full temporary copy first (runners/disk_space.py). Checkpoints and a first copy of the base model stay.
On a Mac, memory that does not fit is written to the same disk as swap, so what is missing in memory is added.

The figures are estimates. ``FACTORS`` holds the measured ones, and docs/engineering/verification has the reports.
"""
from __future__ import annotations

from dataclasses import dataclass
import errno
import os
from pathlib import Path
import shutil
import sys
import tempfile

from modelanvil.builds.progress import Paused
from modelanvil.file_location import FilesAway, connected
from modelanvil.runners import disk_space
from modelanvil.runners.disk_space import KEEP_FREE

GB = 10**9
CHECKPOINTS = 3  # a guided training run saves three (training/hf_runtime.py: checkpoint_interval)
# Bytes in memory for each byte of a stored model: weights are stored in 16 bits and loaded in 32.
FACTORS = {'loaded': 2.0, 'overhead': 1 * GB}
# Less room than this on top of the need is worth a warning: other programs use the disk too.
TIGHT = 1.25
# With less than this free, writes are failing or about to.
NO_ROOM = 100 * 10**6
FULL = ('disk is full', 'No space left on device')  # what SQLite and PostgreSQL say
# Where the disk is short, a build says how to go on. Nothing is lost while it waits.
FREE_UP = 'Free up space, for example by deleting models you no longer use in Models.'
# Trained values of the 1.7B model's adapter: 24 layers, rank 16, seven projections (training/hf_runtime.py).
LARGE_ADAPTER = 18_087_936


@dataclass(frozen=True)
class Need:
    """The most a build uses at one time, in bytes, from ``step`` to its end."""
    stays: int      # new files in ModelAnvil's data folder
    temporary: int  # the largest temporary copy, on the disk that holds the temporary folder
    required: int   # what the training check itself insists on being free (training/preflight_report.py)
    memory: int     # the largest model loaded at once

    @property
    def disk(self):
        return self.stays + self.temporary


def base_model(tenant, project):
    """``(bytes, copied)``: the size of the base model's weights file, and whether this project holds its own copy yet."""
    from modelanvil.runners.model_spec import guided_base
    from modelanvil.runners.models import ModelVersion
    from modelanvil.runners.training import managed
    source = managed.recommended_source()
    try:
        stored = (managed.model_directory(source) / 'model.safetensors').stat().st_size
    except OSError:
        stored = 2 * guided_base()['parameters']  # not downloaded yet; it stores two bytes for each value
    copied = ModelVersion.all_objects.filter(tenant_id=tenant, project_id=project, revision_no=1,
                                             model__name=managed.managed_name(source, project)).exists()
    return stored, copied


def estimate(base, teacher_bytes=0, *, copied=True, step='write'):
    """What a build needs from ``step`` on.

    ``base`` is the stored size of the base model and ``teacher_bytes`` that of a teacher on this computer (0 for a
    connected one). ``copied`` says whether the project already holds its own copy of the base model.
    """
    if base >= GB:  # an adapter: small checkpoints beside one copy of the base
        checkpoint = 12 * LARGE_ADAPTER + 1024**2
        training, answering, staging = base + checkpoint, base + checkpoint // 3, 2 * base
    else:  # every value is trained: 32-bit weights and two optimizer values for each
        checkpoint = 6 * base + 1024**2
        training, answering, staging = checkpoint, 2 * base, 0
    first = 0 if copied else base
    kept = CHECKPOINTS * checkpoint
    if step == 'evaluate':
        return Need(0, answering, 0, in_memory(base))
    train = Need(first + kept, max(training, answering), first + checkpoint * (CHECKPOINTS + 2) + staging, in_memory(base))
    if step == 'train':
        return train
    # Writing needs its teacher's copy while nothing else is there yet, so only the larger of the two moments counts.
    teacher_first = teacher_bytes > train.stays + train.temporary
    return Need(train.stays, max(train.temporary, teacher_bytes - train.stays if teacher_first else 0), train.required,
                max(train.memory, in_memory(teacher_bytes) if teacher_bytes else 0))


def in_memory(stored):
    return int(stored * FACTORS['loaded']) + FACTORS['overhead']


def _free(path):
    path = Path(path)
    while not path.exists():
        path = path.parent
    return os.stat(path).st_dev, shutil.disk_usage(path).free


def files_away():
    """Whether the drive that holds the model files is unplugged."""
    from django.conf import settings
    return bool(settings.MODELANVIL_FILES_FOLDER) and not connected(settings.MODELANVIL_FILES_FOLDER)


def shortage(need):
    """``(level, needed, free)`` for the disk that fits worst: level is 'enough', 'tight' or 'short'."""
    from modelanvil.artifacts.storage import artifact_storage_backend
    from modelanvil.ops.system_monitor import memory_sample
    stays = need.stays
    if sys.platform == 'darwin':
        available = memory_sample()['available_bytes']
        stays += max(0, need.memory - available) if available is not None else 0
    if files_away():
        raise FilesAway  # the free space seen there now is that of another disk
    root = getattr(artifact_storage_backend(), 'root', None)
    here, there = _free(root or disk_space.temporary_folder()), _free(disk_space.temporary_folder())
    if here[0] == there[0]:
        wanted = [(max(stays + need.temporary, need.required), here[1])]
    else:
        wanted = [(max(stays, need.required), here[1]), (need.temporary, there[1])]
    worst = ('enough', 0, 0)
    for used, free in wanted:
        needed = used + min(used, KEEP_FREE)
        level = 'short' if free < needed else 'tight' if free < TIGHT * needed else 'enough'
        if ('enough', 'tight', 'short').index(level) >= ('enough', 'tight', 'short').index(worst[0]):
            worst = (level, needed, free)
    return worst


def is_full(exc):
    """Whether a step failed because nothing more can be written.

    The error says so, or a write or the server itself broke without a reason while there is no room left at all. A
    refusal or a missing file on a nearly full disk keeps its own reason: waiting for room would hide it."""
    unnamed = False
    while exc is not None:
        if (isinstance(exc, OSError) and disk_space.is_full(exc)) or any(words in str(exc) for words in FULL):
            return True
        # Other system and database errors (a missing file, a lost connection, a locked database) are not about room.
        unnamed = unnamed or 'disk I/O error' in str(exc) or getattr(exc, 'errno', None) == errno.EIO or getattr(exc, 'status', None) == 500
        exc = exc.__cause__ or exc.__context__
    if not unnamed:
        return False
    from modelanvil.artifacts.storage import artifact_storage_backend
    folders = (getattr(artifact_storage_backend(), 'root', None), tempfile.gettempdir())
    return any(_free(folder)[1] < NO_ROOM for folder in folders if folder)


def low_memory(teacher_bytes):
    """``(needed, free)`` when a teacher on this computer does not fit in the memory that is free now, else None."""
    from modelanvil.ops.system_monitor import memory_sample
    needed, free = in_memory(teacher_bytes), memory_sample()['available_bytes']
    return (needed, free) if free is not None and free < needed else None


def size(value):
    return f'{value / GB:.1f} GB'


def disk_message(needed, free):
    return f'needs about {size(needed)} of free disk space and {size(free)} is free'


def teacher_files(model, tenant, project):
    """The stored size of a teacher on this computer, after checking that its files are all there."""
    from modelanvil.runners import inference
    from modelanvil.runners.models import ModelVersion
    version = ModelVersion.all_objects.select_related('tokenizer').filter(tenant_id=tenant, model_version_id=model).first()
    if version is None:
        raise ValueError('It is not in this project.')
    with inference.listing_models():
        files = inference.snapshot(version, tenant, project)['files']
        inference._check_records(files, tenant, project)
    return sum(ref['byte_size'] for ref in files.values())


def need_from(build, step, teacher_bytes=0):
    base, copied = base_model(build.tenant_id, build.project_id)
    return estimate(base, teacher_bytes, copied=copied, step=step)


def wait_for_disk(build, step):
    """Pause before a step that would fill the disk. The next pass looks again, so freeing space is all it takes."""
    level, needed, free = shortage(need_from(build, step))
    if level == 'short':
        raise Paused(f'Waiting for disk space: this step {disk_message(needed, free)}. {FREE_UP} The build then carries on by itself.')


def wait_for_drive(build, step):
    """Pause while the drive with the model files is unplugged. Training that failed for want of them starts again later."""
    if step == 'approve' or not files_away():
        return
    if step == 'train' and build.training_run:
        from modelanvil.runners.models import TrainingRun
        if TrainingRun.all_objects.filter(tenant_id=build.tenant_id, run_id=build.training_run, status='failed').exists():
            build.training_run = ''
    raise Paused('Waiting for the drive with your model files. The build then carries on by itself.')
