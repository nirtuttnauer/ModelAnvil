"""How a build moves along: the state of its steps, its claim, its working time, and saving it.

Every step of a build and the runner that drives them use this file. What a step does is in ``steps/``."""
from __future__ import annotations

import logging
import time
from datetime import timedelta

from django.db import transaction
from django.utils import timezone
from django.utils.dateparse import parse_datetime

from modelanvil import stay_awake
from modelanvil.builds import keys, verdicts
from modelanvil.builds.models import ModelBuild

log = logging.getLogger(__name__)
class StepError(Exception):
    pass


class Paused(Exception):
    """The computer is busy with someone else's chat or training, or its disk is full. The build waits and carries on by itself."""


CLAIM = timedelta(minutes=10)
# Training runs in another process and is only looked at now and then. A longer gap between two looks means the app was
# closed or the computer slept, so it does not count as work.
TRAINING_GAP = timedelta(seconds=60)
# Fields that people change through the API while a runner may be working on the same build.
PEOPLES = ('test_cases', 'removed_cases', 'approved_at', 'approved_by', 'test_version_id')


def work_clock():
    """Seconds that never jump with the wall clock. On macOS and Linux they also stand still while the computer sleeps."""
    return time.monotonic()


def count_work(build, step_id):
    """Add the time since the last count to a step's working time. A gap longer than the claim was not work: nobody held it."""
    now, last = work_clock(), getattr(build, 'counted_at', None)
    build.counted_at = now
    if last is not None and 'seconds' in build.work and 0 < now - last <= CLAIM.total_seconds():
        add_work(build, step_id, now - last)


def add_work(build, step_id, seconds):
    done = build.work['seconds']
    build.work = {**build.work, 'seconds': {**done, step_id: round(done.get(step_id, 0) + seconds, 3)}}


def count_elsewhere(build, step_id):
    """Work in another process, such as training, goes on between two looks at it, whichever process looks."""
    last = parse_datetime(build.work.get('at') or '')
    gap = timezone.now() - last if last else None
    if gap and timedelta(0) < gap <= TRAINING_GAP:
        add_work(build, step_id, gap.total_seconds())


def times(build):
    """(working seconds, waiting seconds) since the build started, or (None, None) for a build from before this was counted."""
    if 'seconds' not in build.work:
        return None, None
    worked = sum(build.work['seconds'].values())
    elapsed = ((build.finished_at or timezone.now()) - build.started_at).total_seconds() if build.started_at else 0
    return round(worked), max(0, round(elapsed - worked))


def renew(build):
    """Hold the claim while a long step makes progress, so another runner never starts the same step twice."""
    now = timezone.now()
    count_work(build, getattr(build, 'at_work', build.step))
    keys.extend_key(build)  # a step can last through days of sleep
    build.claimed_until = now + CLAIM
    if stay_awake.builds.state == stay_awake.ON:
        stay_awake.builds.hold()  # asks again if the system's own tool was stopped during a step that lasts hours
    if stay_awake.builds.state:  # '' when another process carries the builds, such as a web request that only polls
        build.awake = {'state': stay_awake.builds.state, 'at': now.isoformat()}
    ModelBuild.all_objects.filter(pk=build.pk).update(claimed_until=build.claimed_until, awake=build.awake, work=build.work)


def step_of(build, step_id):
    return next(item for item in build.steps if item['id'] == step_id)


def mark(build, step_id, state, note=None):
    item = step_of(build, step_id)
    now = timezone.now().isoformat()
    since, tries = parse_datetime(item.pop('paused_at', None) or ''), item.pop('busy_tries', 0)
    if since:
        log.info('model build %s waited %d s for a busy computer or a full disk (%d tries)', build.build_id, (timezone.now() - since).total_seconds(), tries)
    if state in ('running', 'waiting') and not item['started_at']:
        item['started_at'] = now
    if state in ('done', 'skipped', 'failed'):
        item['finished_at'] = now
        item['started_at'] = item['started_at'] or now
    item['state'] = state
    if note is not None:
        item['note'] = note[:500]
    if state == 'running' and build.pk:
        renew(build)


def pause(build, step, note):
    """Say what a build waits for. The wait is one line in the log, written by ``mark`` when it is over."""
    item = step_of(build, step)
    now = timezone.now().isoformat()
    item.update(state='running', note=note, started_at=item['started_at'] or now, paused_at=item.get('paused_at') or now,
                busy_tries=item.get('busy_tries', 0) + 1)


def move_on(build, step_id, state='done', note=None):
    mark(build, step_id, state, note)
    # The build's own order, not STEPS. Steps that were done ahead, while the test waited for approval, are passed over.
    after = build.steps[[item['id'] for item in build.steps].index(step_id) + 1:]
    following = next((item['id'] for item in after if item['state'] not in ('done', 'skipped')), None)
    if following:
        build.step = following
    else:
        finish(build, 'completed')


def approve(build):
    """Pass the approval step of a build whose test a person approved."""
    build.status = 'running'
    move_on(build, 'approve', note='Approved.')


def store(build, fields=None):
    """Save a runner's work without undoing what people did meanwhile: edits to an open test, its approval, a cancel."""
    with transaction.atomic():
        row = ModelBuild.all_objects.select_for_update().only('status', *PEOPLES).filter(pk=build.pk).first()
        # A stopped new comparison leaves the build as finished as it was.
        if row is None or (row.status == 'cancelled' and build.status != 'cancelled') or (row.status == 'completed' and build.result.get('comparing_again')):
            return
        if row.status == 'waiting' or row.approved_at:
            approved_now = row.approved_at and not build.approved_at
            for name in PEOPLES:
                setattr(build, name, getattr(row, name))
            if approved_now and build.status == 'waiting' and build.step == 'approve':
                approve(build)
        build.save(update_fields=[*fields, 'status', 'step', 'steps', 'updated_at'] if fields else None)


def finish(build, status, error=''):
    if again := build.result.pop('comparing_again', None):
        # Only the new comparison stopped. The version is as finished as before, with the result it had.
        build.result = {**{key: value for key, value in build.result.items() if key not in ('answers', 'answers_on_cpu', 'answer_seconds')}, 'compared': again['compared']}
        if error:
            build.result['comparison_stopped'] = error[:2000]
        step_of(build, 'evaluate').update(state='done', title=f'Compare with {verdicts.versus(again["compared"])}')
        status, error, build.step = 'completed', '', 'deploy'
    build.status = status
    build.error = error[:2000]
    build.finished_at = timezone.now()
    build.claimed_until = None
    keys.revoke_key(build)


def cancelled(build):
    return ModelBuild.all_objects.filter(pk=build.pk, status='cancelled').exists()


def tests_first(build):
    return any(item['id'] == 'test' for item in build.steps)
