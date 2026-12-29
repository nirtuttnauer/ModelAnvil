"""One notice when a build finishes, stops on a problem or waits for its test cases to be approved.

The desktop app shows them as system notifications. The backend writes each notice as a small file in
``<data folder>/notices/`` and the shell (desktop/src-tauri/src/notices.rs) removes the file and shows it, the same
hand-off updates use (modelanvil/desktop_updates.py). Files wait there while the shell is not running.

``ModelBuild.noticed`` remembers the last thing a build was announced for, so a notice is written once however often
the build is looked at, and a stop between saving the build and writing the notice is made up for on the next pass.

A notice holds the build's name and how it went, never example text, labels, answers or an error message (errors can
name labels). Nothing is sent anywhere.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from django.conf import settings
from django.db import transaction

from modelanvil.builds import names
from modelanvil.builds.models import ModelBuild
from modelanvil.core.decision_report import BETTER, NO_CLEAR_DIFFERENCE, TOO_FEW_CASES, WORSE

log = logging.getLogger(__name__)
ANNOUNCED = ('waiting', 'completed', 'failed')
# Builds that had already ended or were waiting when notices were added (migration 0008) are never announced.
BEFORE = 'before'
FINISHED = {BETTER: 'Finished: better than the base model.', WORSE: 'Finished: worse than the base model.',
            NO_CLEAR_DIFFERENCE: 'Finished: no clear difference from the base model.', TOO_FEW_CASES: 'Finished: too few test cases to tell.'}
CHOOSE = 'It is not live yet: look at its score and choose.'


def available() -> bool:
    """Only the desktop app has a shell that shows notices."""
    return bool(settings.MODELANVIL_DESKTOP)


def folder() -> Path:
    return Path(settings.MODELANVIL_HOME) / 'notices'


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value), encoding='utf-8')
    os.replace(temporary, path)


def enabled() -> bool:
    try:
        return json.loads((folder() / 'settings.json').read_text(encoding='utf-8')).get('enabled') is not False
    except (OSError, ValueError, AttributeError):
        return True


def set_enabled(on: bool) -> None:
    _write(folder() / 'settings.json', {'enabled': on})
    if not on:
        for path in folder().glob('build-*.json'):
            path.unlink(missing_ok=True)


def key(build) -> str:
    """What there is to announce now, or ''. A build that stops, is carried on and stops again has two different keys."""
    if build.status not in ANNOUNCED:
        return ''
    at = build.finished_at if build.status != 'waiting' else None
    return f'{build.status}:{int(at.timestamp() * 1000)}' if at else build.status


def body(build) -> str:
    from modelanvil.builds import pipeline, verdicts
    if build.status == 'waiting':
        return 'Waiting for you: check the blind test so it can train.'
    if build.status == 'failed':
        # Not always build.step: training examples are written while the test waits for approval.
        stopped = next((item['id'] for item in build.steps if item['state'] == 'failed'), build.step)
        return f'Stopped at "{pipeline.KINDS[stopped].title}". Open it to see why and carry on.'
    evaluation = verdicts.evaluation_of(build)
    if not evaluation:
        return 'Finished. Compare the answers of both models.'
    words = FINISHED[evaluation['outcome']].replace(verdicts.OPPONENTS['base'], verdicts.OPPONENTS[evaluation.get('against', 'base')])
    return words if evaluation['outcome'] != BETTER or build.result.get('deployment') else f'{words} {CHOOSE}'


def announce(build) -> bool:
    """Write the notice for what a build just did, once. Returns whether there was something new to say."""
    now = key(build)
    try:
        if not now and build.noticed == BEFORE:  # an old build was carried on or approved: what it does next is news
            ModelBuild.all_objects.filter(pk=build.pk).update(noticed='')
            build.noticed = ''
        if not now or build.noticed in (now, BEFORE):
            return False
        with transaction.atomic():
            # The file is written before the change is final: a stop in between repeats the same file instead of losing it.
            if not ModelBuild.all_objects.filter(pk=build.pk, noticed=build.noticed).update(noticed=now):
                return False  # another process was first
            if available() and enabled():
                # The address is buildHash in web/src/api/model-builds.ts.
                _write(folder() / f'build-{build.build_id}-{now.replace(":", "-")}.json',
                       {'title': names.text({'name': build.model.name, 'version': build.version, 'made_at': None}), 'body': body(build), 'open': f'#model?build={build.build_id}'})
    except OSError as exc:
        log.warning('the notice for model build %s could not be written: %s', build.build_id, exc)
        return False
    except Exception:  # noqa: BLE001 - the build's own work is saved by now, and the next pass tries the notice again
        log.exception('the notice for model build %s failed', build.build_id)
        return False
    build.noticed = now
    return True


def catch_up() -> int:
    """Announce what an interrupted process did not get to. Runs with every pass of the build runner."""
    # Only the columns a key needs: this runs every few seconds, and a build's examples are large.
    due = ModelBuild.all_objects.filter(status__in=ANNOUNCED).exclude(noticed=BEFORE).only('status', 'finished_at', 'noticed').order_by('-updated_at')[:50]
    return sum(announce(build) for build in due)
