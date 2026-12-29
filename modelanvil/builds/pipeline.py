"""Carry a model build through its steps without clicks: blind test, approve, write, train, evaluate, package, deploy.

Each step is an ordinary public API call made in-process on behalf of the person who started the build (the same
dispatcher the agent tools use), so roles, project limits, budgets, preflight and audit all apply unchanged. The
build holds its own short-lived API key for that, created when the build starts and switched off when it ends.

``advance(build)`` does one unit of work and returns. A runner (``manage.py run_model_builds``) calls it in a loop;
reading a build also advances the cheap polling steps, so a build moves while someone is watching even without one.

The blind test is written first. While it waits for a person, the runner writes the training examples; it never trains
before the test is approved. From the moment the test is open it belongs to people, so a runner's saves (``_store``)
leave the test and its approval alone.
"""
from __future__ import annotations

import hashlib
import itertools
import logging
import math
import re
import time
import zlib
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from statistics import median

from django.db import transaction
from django.utils import timezone
from django.utils.dateparse import parse_datetime

from modelanvil.builds.models import ACTIVE, STEPS, ModelBuild
from modelanvil import stay_awake
from modelanvil.builds import blind_test, fixed_tests, homes, needs, notices, own_data, sent, teacher, teachers
from modelanvil.data import row_sources
from modelanvil.data.copies import Copies
from modelanvil.core.decision_report import BETTER, DECISIVE_CASES, NO_CLEAR_DIFFERENCE, TOO_FEW_CASES, WORSE, explain, judge, judge_counts, wilson_interval
from modelanvil.core.tenancy import get_active_project, get_active_tenant, set_active_project, set_active_tenant

log = logging.getLogger(__name__)
CLAIM = timedelta(minutes=10)
KEY_LIFETIME = timedelta(days=3)
HEAVY = ('test', 'write', 'evaluate')
# A build that has been waiting for a busy computer this long no longer keeps it awake.
LONG_PAUSE = timedelta(minutes=30)
# Training runs in another process and is only looked at now and then. A longer gap between two looks means the app was
# closed or the computer slept, so it does not count as work.
TRAINING_GAP = timedelta(seconds=60)
# Fields that people change through the API while a runner may be working on the same build.
PEOPLES = ('test_cases', 'removed_cases', 'approved_at', 'approved_by', 'test_version_id')
# A connected provider that times out or rate-limits is asked again after these waits before the build gives up.
RETRY_SECONDS = (2, 15, 60)
# The wall clock running this much ahead of the time a question took means the computer slept while it was asked.
SLEPT = timedelta(seconds=60)
# An unclaimed build that a runner has not touched for this long has no runner.
STALLED_AFTER = timedelta(seconds=60)
# Refusals that say the GPU can't hold or run the model, so the CPU is worth trying. Anything else would fail there too.
GPU_REFUSED = re.compile(r'could not load or generate|memory|non-finite|\bGPU\b|\bMPS\b|\bCUDA\b|\bdevice\b', re.I)
ON_CPU = ' The GPU could not run it, so it runs on the CPU, which is slower.'
PLAN_SEED = 7
TEST_SEED = 500_000  # keeps the blind test's plan and samples apart from the training examples'
SEEDS_PER_EXAMPLE = 10  # more sampled calls than one example can make, so a resumed run never repeats a seed
TITLES = {'test': 'Write the blind test', 'write': 'Write training examples', 'hold_out': 'Hold out a blind test', 'approve': 'Approve test cases', 'train': 'Train',
          'evaluate': 'Score against the base model', 'package': 'Package', 'deploy': 'Deploy'}

OWN_TITLES = {'test': 'Set aside a blind test from your examples', 'write': 'Fill labels that are short'}

OUTCOME_WORDS = {BETTER: 'Better than the base model', WORSE: 'Worse than the base model',
                 NO_CLEAR_DIFFERENCE: 'No clear difference', TOO_FEW_CASES: 'Too few cases to tell'}

# What a next version was compared with: the version that was live when it was compared, or the one it was built from when none was.
OPPONENTS = {'live': 'the live version', 'previous': 'the version before it', 'base': 'the base model'}



def versus(compared):
    """The version a next one is compared with, in words."""
    if not compared or not compared.get('model'):
        return OPPONENTS['base']
    number = compared['version']
    return (f'version {number}' + (', the live one' if compared['kind'] == 'live' else '')) if number else OPPONENTS[compared['kind']]


HELD_BACK = {
    WORSE: 'Not live: the trained model scored worse than the base model on the blind test.',
    NO_CLEAR_DIFFERENCE: 'Not live: the blind test found no clear difference from the base model.',
    TOO_FEW_CASES: f'Not live: the blind test had fewer than {DECISIVE_CASES} cases, too few to show whether training helped.',
}


class StepError(Exception):
    pass


class Paused(Exception):
    """The computer is busy with someone else's chat or training, or its disk is full. The build waits and carries on by itself."""


def is_busy(exc):
    """Whether a refused call only means the device or the model slot is taken right now (device_admission, inference)."""
    return 'is busy' in f'{exc.message} {exc.details or ""}'


def use_version(build, version):
    """Give a new build a fixed test instead of letting the teacher write one. With review on, a person can still change it,
    which makes a new version; without, the approval it already has counts. A build from the person's own rows still has its
    test step, where it finds the rows the test already asks (``hold_out_own``)."""
    build.test_version, build.test_cases = version, fixed_tests.cases_of(version)
    if build.source:
        _step(build, 'test')['title'] = 'Use an approved blind test'
    else:
        _next(build, 'test', 'skipped', _uses(version))


def _uses(version):
    return f'Uses version {version.revision_no} of "{version.suite.name}": {version.cases_count} cases.'


def initial_steps(task, *, own=False):
    """A build's steps in order. With the person's own rows the blind test comes out of them, and only gaps are written."""
    from modelanvil.runners.model_spec import is_preview
    titles = {**TITLES, 'evaluate': 'Answer the blind test side by side'} if is_preview(task) else dict(TITLES)
    if own:
        titles.update(OWN_TITLES)
    return [{'id': step, 'title': titles[step], 'state': 'pending', 'note': '', 'started_at': None, 'finished_at': None} for step in STEPS]


def fill_brief(spec, wanted):
    """The teacher's brief for the training rows a build from the person's own examples is short of."""
    return {**brief_for(spec), 'count': sum(wanted.values()), 'test': 0, 'wanted': wanted, 'decline_share': 0.0}


def brief_for(spec):
    from modelanvil.runners.model_spec import teacher_brief
    base = teacher_brief(spec)
    label = spec['task'] in ('classification', 'guardrail')
    # Builds started before the blind test was counted separately split their examples instead (teacher.hold_out).
    test = spec.get('test_cases', 0)
    return {'mode': 'label' if label else 'assistant', 'task': spec['description'], 'rules': base['rules'],
            'labels': list(spec['labels']) if label else [], 'language': spec['language'], 'count': spec['examples'] + test, 'test': test,
            'decline_share': 0.25 if spec['task'] == 'chat' else 0.0}


def scorer_config(spec):
    if spec['metric'] == 'label':
        # Strict: the answer must BE the label (or start with it). A long reply that merely mentions the word fails,
        # because a sorter that rambles is not doing the job.
        return {'labels': list(spec['labels']), 'strict': True}
    return {'threshold': 1.0 if spec['metric'] == 'json_match' else 0.5}


# ---------------------------------------------------------------------------
# Credentials and the in-process API caller
# ---------------------------------------------------------------------------

def issue_key(build, *, user=None, role=None):
    """A key for this build alone: project-bound, capped by the starter's role, expiring in three days. No secret is kept."""
    from modelanvil.identity.models import ApiKey, Role, generate_api_key, role_at_least
    _, hashed = generate_api_key()
    granted = Role.ENGINEER if role is None or role_at_least(role, Role.ENGINEER) else role
    return ApiKey.objects.create(tenant_id=build.tenant_id, project_id=build.project_id, name=f'Model build {str(build.build_id)[-12:]}',
                                 secret_hash=hashed, role=granted, created_by=user, expires_at=timezone.now() + KEY_LIFETIME)


def extend_key(build):
    """Keep the key alive while the build is still moving, e.g. after days waiting for test-case approval or asleep."""
    from modelanvil.identity.models import ApiKey
    now = timezone.now()
    if build.agent_key_id:
        ApiKey.objects.filter(pk=build.agent_key_id, is_active=True, expires_at__lt=now + KEY_LIFETIME / 2).update(expires_at=now + KEY_LIFETIME)


def revoke_key(build):
    from modelanvil.identity.models import ApiKey
    if build.agent_key_id:
        ApiKey.objects.filter(pk=build.agent_key_id).update(is_active=False)


class _Outer:
    """The pieces of a request the dispatcher copies onto each in-process call."""
    scheme = 'http'

    def __init__(self, host):
        self._host = host or 'localhost'
        self.META = {'REMOTE_ADDR': '127.0.0.1'}

    def get_host(self):
        return self._host


def context_for(build):
    from modelanvil.agent_access.dispatch import Dispatcher
    from modelanvil.agent_access.tools import Context
    if not build.agent_key_id:
        raise StepError('This build has no credentials. Start it again.')
    dispatcher = Dispatcher(_Outer(build.host), agent_key_id=build.agent_key_id, project_id=build.project_id)
    return Context(dispatcher=dispatcher, project_id=str(build.project_id))


def gpu_for(ctx, *models):
    """The GPU every one of these models can chat on, or None for the default device (CPU, or the provider's own)."""
    from modelanvil.agent_access.tools import rows
    devices = {str(m.get('id')): m.get('devices') or [] for m in rows(ctx.ok('GET', '/inference/models/', 'Listing chat models'))}
    shared = [d for d in devices.get(models[0], []) if d == 'mps:0' or d.startswith('cuda:')]
    return next((d for d in shared if all(d in devices.get(m, []) for m in models)), None)


def chat_with(ctx, model, seed=None, place=None, beat=lambda: None, timings=None):
    """A ``chat(messages, max_tokens, temperature)`` for the teacher and the blind test.

    Local models sample with a fixed seed unless told otherwise, so the same prompt at temperature 0.7 returns the
    same text every time and a rewrite repeats the rejected message. With ``seed`` set, every sampled call gets the
    next seed (still reproducible for a build); greedy calls (temperature 0) need none.

    ``place`` is ``{'device': ...}``. When the GPU refuses the model (usually memory) the call moves to the CPU, and
    so does every later call sharing that ``place``; ``place['moved']`` then says so. Other failures are tried once more.
    ``beat`` is called before each question to renew the build's claim. ``timings`` collects the seconds each answer took,
    without waits or failed tries.
    """
    from modelanvil.agent_access.tools import ToolError, _chat
    calls = itertools.count()
    place = {'device': None} if place is None else place

    def ask(messages, max_tokens, temperature, sample_seed):
        waits, again, asked = iter(RETRY_SECONDS), True, False
        while True:
            beat()
            started, asked_at = time.monotonic(), timezone.now()
            try:
                with sent.asking_again(asked):
                    asked = True
                    answer = _chat(ctx, model, messages, max_tokens, temperature, seed=sample_seed, device=place['device'])
                if timings is not None:
                    timings.append(time.monotonic() - started)
                return answer
            except ToolError as exc:
                if is_busy(exc):
                    raise Paused from None
                if timezone.now() - asked_at > timedelta(seconds=time.monotonic() - started) + SLEPT:
                    continue  # the computer slept in the middle of this question, which cuts connections and runs out every time limit
                if place['device']:
                    if GPU_REFUSED.search(f'{exc.message} {exc.details or ""}'):
                        place.update(device=None, moved=True)
                        continue
                    if again:
                        again = False
                        time.sleep(RETRY_SECONDS[0])
                        continue
                wait = next(waits, None) if 'External ' in exc.message else None
                if wait is None:
                    raise
                time.sleep(wait)

    def chat(messages, max_tokens, temperature):
        sample_seed = (seed + next(calls)) % 2147483647 if seed is not None and temperature > 0 else None
        return ask(messages, max_tokens, temperature, sample_seed).get('reply') or ''
    return chat


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def work_clock():
    """Seconds that never jump with the wall clock. On macOS and Linux they also stand still while the computer sleeps."""
    return time.monotonic()


def _count(build, step_id):
    """Add the time since the last count to a step's working time. A gap longer than the claim was not work: nobody held it."""
    now, last = work_clock(), getattr(build, 'counted_at', None)
    build.counted_at = now
    if last is not None and 'seconds' in build.work and 0 < now - last <= CLAIM.total_seconds():
        _add_work(build, step_id, now - last)


def _add_work(build, step_id, seconds):
    done = build.work['seconds']
    build.work = {**build.work, 'seconds': {**done, step_id: round(done.get(step_id, 0) + seconds, 3)}}


def _count_training(build):
    """Training goes on between two looks at it, whichever process looks."""
    last = parse_datetime(build.work.get('at') or '')
    gap = timezone.now() - last if last else None
    if gap and timedelta(0) < gap <= TRAINING_GAP:
        _add_work(build, 'train', gap.total_seconds())


def times(build):
    """(working seconds, waiting seconds) since the build started, or (None, None) for a build from before this was counted."""
    if 'seconds' not in build.work:
        return None, None
    worked = sum(build.work['seconds'].values())
    elapsed = ((build.finished_at or timezone.now()) - build.started_at).total_seconds() if build.started_at else 0
    return round(worked), max(0, round(elapsed - worked))


def _renew(build):
    """Hold the claim while a long step makes progress, so another runner never starts the same step twice."""
    now = timezone.now()
    _count(build, getattr(build, 'at_work', build.step))
    extend_key(build)  # a step can last through days of sleep
    build.claimed_until = now + CLAIM
    if stay_awake.builds.state == stay_awake.ON:
        stay_awake.builds.hold()  # asks again if the system's own tool was stopped during a step that lasts hours
    if stay_awake.builds.state:  # '' when another process carries the builds, such as a web request that only polls
        build.awake = {'state': stay_awake.builds.state, 'at': now.isoformat()}
    ModelBuild.all_objects.filter(pk=build.pk).update(claimed_until=build.claimed_until, awake=build.awake, work=build.work)


def _step(build, step_id):
    return next(item for item in build.steps if item['id'] == step_id)


def _mark(build, step_id, state, note=None):
    item = _step(build, step_id)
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
        _renew(build)


def _pause(build, step, note):
    """Say what a build waits for. The wait is one line in the log, written by ``_mark`` when it is over."""
    item = _step(build, step)
    now = timezone.now().isoformat()
    item.update(state='running', note=note, started_at=item['started_at'] or now, paused_at=item.get('paused_at') or now,
                busy_tries=item.get('busy_tries', 0) + 1)


def _next(build, step_id, state='done', note=None):
    _mark(build, step_id, state, note)
    # The build's own order, not STEPS. Steps that were done ahead, while the test waited for approval, are passed over.
    after = build.steps[[item['id'] for item in build.steps].index(step_id) + 1:]
    following = next((item['id'] for item in after if item['state'] not in ('done', 'skipped')), None)
    if following:
        build.step = following
    else:
        _finish(build, 'completed')


def approve(build):
    """Pass the approval step of a build whose test a person approved."""
    build.status = 'running'
    _next(build, 'approve', note='Approved.')


def _store(build, fields=None):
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


def work_step(build):
    """The step there is work on, or None while nothing can be done before a person approves the test."""
    if build.status != 'waiting' or build.step != 'approve' or build.approved_at:
        return build.step
    write = next((item for item in build.steps if item['id'] == 'write'), None)
    return 'write' if write and write['state'] not in ('done', 'skipped') else None


def _finish(build, status, error=''):
    if again := build.result.pop('comparing_again', None):
        # Only the new comparison stopped. The version is as finished as before, with the result it had.
        build.result = {**{key: value for key, value in build.result.items() if key not in ('answers', 'answers_on_cpu', 'answer_seconds')}, 'compared': again['compared']}
        if error:
            build.result['comparison_stopped'] = error[:2000]
        _step(build, 'evaluate').update(state='done', title=f'Compare with {versus(again["compared"])}')
        status, error, build.step = 'completed', '', 'deploy'
    build.status = status
    build.error = error[:2000]
    build.finished_at = timezone.now()
    build.claimed_until = None
    revoke_key(build)


SIZE_IN_NAME = re.compile(r'(?<![\d.])(\d+(?:\.\d+)?)\s?([mb])\b', re.IGNORECASE)


def size_in_name(name):
    """Parameters read from a model name ("SmolLM2-1.7B-Instruct" -> 1.7e9), or 0 when the name does not say."""
    found = SIZE_IN_NAME.findall(name or '')
    return max((float(n) * (1e9 if unit.lower() == 'b' else 1e6) for n, unit in found), default=0)


def short_rows(build):
    """`` (label: 3 more)`` for the labels of the person's own rows that need more, or nothing."""
    short = ', '.join(f'{label}: {n} more' for label, n in ((build.result.get('split') or {}).get('fill') or {}).items() if label != 'help')
    return f' ({short})' if short else ''


def pick_teacher(ctx, build):
    """``(model id, note)``: the teacher the person chose, or the largest local model when they chose this computer.

    Only the choice saved with the build counts. When it cannot be used the build stops and says why; it never
    moves to another provider, and never from this computer to an outside one."""
    from modelanvil.agent_access.tools import rows
    choice = build.teacher_choice or {}
    if choice.get('where') == teachers.NOBODY:
        # The rows were enough when the build started, so nobody was asked who may write more.
        raise StepError(f'Your examples now have too few rows to train on{short_rows(build)}. Nothing was sent to a teacher model. '
                        'Start the build again and choose who writes the missing ones, or add rows.')
    if choice.get('where') == teachers.OUTSIDE:
        now = next((item for item in teachers.outside(build.tenant_id, build.project_id) if item['id'] == choice['model']), None)
        if now is None or any(now[key] != choice[key] for key in teachers.CONNECTION):
            changed = 'is not available in this project any more' if now is None else 'now goes to a different address or model'
            raise StepError(f'{choice["name"]}, the teacher chosen for this build, {changed}. Nothing was sent to another model. '
                            'Allow it again under Privacy and data in Settings and carry on, or start a new build with another teacher.')
        return choice['model'], ''
    listed = rows(ctx.ok('GET', '/inference/models/', 'Listing chat models'))
    if not choice and ((build.plan.get('teacher') or {}).get('outside') or any(
            m['id'] == build.teacher_model and m.get('owned_by') == 'external-provider' for m in listed)):
        raise StepError('This build was started before ModelAnvil saved who may receive its text, so nothing more is sent outside this computer. '
                        'Start it again and choose who writes the examples.')
    local = [m for m in listed if m.get('owned_by') != 'external-provider']
    wanted = build.teacher_model or choice.get('model')
    if wanted:
        if not any(str(m['id']) == wanted for m in local):
            raise StepError(f'{choice.get("name") or "The local model chosen as teacher"} cannot be used on this computer any more. '
                            'Nothing was sent outside. Add the model again in Models and carry on, or start a new build with another teacher.')
        return wanted, ''
    untrained = [m for m in local if not m.get('training_run_id') and not m.get('deployment')]
    if not untrained:
        if build.source:
            raise StepError(f'Your examples have too few rows to train on{short_rows(build)}. This build stays on this computer, and there is no '
                            'chat model here to write the missing ones. Add rows and start again, or download a model in Models and carry on.')
        raise StepError('This build stays on this computer, and there is no chat model here to write the examples. '
                        'Download one in Models and carry on, or start a new build with another teacher.')
    best = max(untrained, key=lambda m: size_in_name(m.get('name') or str(m.get('id'))))
    trained = (build.plan.get('base_model') or {}).get('name') or ''
    note = ''
    if trained and trained.lower() in str(best.get('name') or '').lower():
        note = (f'The only teacher available is {best.get("name")}, the same model being trained, so examples and reviews '
                'may be weaker. Connect a larger chat model for better results.')
    return str(best['id']), note


def needs_teacher(build):
    """Whether a teacher model still has something to write. A person's own examples may be enough without one."""
    if not any(item['id'] in ('test', 'write') and item['state'] not in ('done', 'skipped') for item in build.steps):
        return False
    if not build.source and 'rows' not in build.result:
        return True
    split = (build.result or {}).get('split')  # known once the rows are divided; before that, go by the plan
    return bool(split['fill'] if split else build.plan['writing']['examples'])


def check_start(build):
    """Refuse (``StepError``) a build that cannot finish on this computer, before it works for hours. Returns what to warn about.

    A carried-on build is checked for the steps it still has to do."""
    from modelanvil.agent_access.tools import ToolError, rows
    from modelanvil.runners.external_inference import only_target
    writing = needs_teacher(build)
    size, name = 0, ''
    if writing:
        ctx = context_for(build)
        try:
            chosen, _ = pick_teacher(ctx, build)
            found = next((m for m in rows(ctx.ok('GET', '/inference/models/', 'Listing chat models')) if str(m.get('id')) == chosen), None)
        except ToolError as exc:
            raise StepError(exc.message) from None
        if found is None:
            raise StepError('The chosen teacher model is not available in this project. Choose another one, or connect it again.')
        name = str(found.get('name') or chosen)
        if found.get('owned_by') == 'external-provider':
            with only_target(teachers.allowed_target(build), sent.recorder(build)), sent.purpose(sent.TESTING):
                check_teacher_answers(ctx, chosen, name)
        else:
            try:
                size = needs.teacher_files(chosen, build.tenant_id, build.project_id)
            except ValueError as exc:
                raise StepError(f'The teacher model {name} cannot be used: {exc} Choose another one, or download it again in Models.') from None
    if build.step in ('package', 'deploy'):
        return []  # the model is made and tested; what is left is bookkeeping
    level, needed, free = needs.shortage(need_from(build, 'write' if writing else 'evaluate' if build.step == 'evaluate' else 'train', size))
    if level == 'short':
        raise StepError(f'This build {needs.disk_message(needed, free)}. {needs.FREE_UP} Then try again.')
    warnings = []
    if level == 'tight':
        warnings.append(f'Disk space is tight: this build {needs.disk_message(needed, free)}. If it runs out, the build waits until there is room.')
    if size and (low := needs.low_memory(size)):
        warnings.append(f'Memory is low for the teacher {name}: it needs about {needs.size(low[0])} and {needs.size(low[1])} is free, so writing may be '
                        'very slow. Close other programs, or choose a smaller or connected teacher.')
    return warnings


def check_teacher_answers(ctx, model, name):
    """Ask a connected teacher for one short answer: a wrong key or an unplugged provider shows now, not when writing starts."""
    from modelanvil.agent_access.tools import ToolError, _chat
    for wait in (RETRY_SECONDS[0], None):
        try:
            with sent.asking_again(wait is None):
                _chat(ctx, model, [{'role': 'user', 'content': 'Reply with the word ready.'}], 16, 0.0)
            return
        except ToolError as exc:
            if is_busy(exc):
                return  # it is answering someone else, so it works
            if wait is None:
                raise StepError(f'The teacher model {name} did not answer a test message, so this build would stop when it starts writing. '
                                f'Check its connection, or choose another teacher. It said: {said(exc)}') from None
            time.sleep(wait)


def said(exc):
    """The server's own sentence from a refused call, without the codes around it."""
    error = exc.details.get('error') if isinstance(exc.details, dict) else None
    details = error.get('details') if isinstance(error, dict) else None
    sentences = [str(item['message']) for item in details if isinstance(item, dict) and item.get('message')] if isinstance(details, list) else []
    return ' '.join(sentences) or exc.message


def need_from(build, step, teacher_bytes=0):
    base, copied = needs.base_model(build.tenant_id, build.project_id)
    return needs.estimate(base, teacher_bytes, copied=copied, step=step)


def wait_for_disk(build, step):
    """Pause before a step that would fill the disk. The next pass looks again, so freeing space is all it takes."""
    level, needed, free = needs.shortage(need_from(build, step))
    if level == 'short':
        raise Paused(f'Waiting for disk space: this step {needs.disk_message(needed, free)}. {needs.FREE_UP} The build then carries on by itself.')


def wait_for_drive(build, step):
    """Pause while the drive with the model files is unplugged. Training that failed for want of them starts again later."""
    if step == 'approve' or not needs.files_away():
        return
    if step == 'train' and build.training_run:
        from modelanvil.runners.models import TrainingRun
        if TrainingRun.all_objects.filter(tenant_id=build.tenant_id, run_id=build.training_run, status='failed').exists():
            build.training_run = ''
    raise Paused('Waiting for the drive with your model files. The build then carries on by itself.')


def _cancelled(build):
    return ModelBuild.all_objects.filter(pk=build.pk, status='cancelled').exists()


def _write(build, ctx, step, field, brief, *, seed, taken=lambda: (), pause=lambda: False):
    """Let the teacher write one set of examples into ``build.<field>``, saving after each. Returns whether it is complete.

    Every finished example is saved, so a build that was paused or restarted carries on after the last one."""
    model, warning = pick_teacher(ctx, build)
    build.teacher_model = model
    if warning:
        build.result = {**build.result, 'teacher_warning': warning}
    if not build.result.get('dimensions'):
        _mark(build, step, 'running', 'The teacher model is planning how requests vary.')
    _store(build, ['teacher_model', 'result'])
    place, stopped = {'device': gpu_for(ctx, model)}, []

    def progress(done, examples, dimensions):
        verified = sum(e['status'] == 'verified' for e in examples)
        planned = brief['count']
        extra = ' Writing more to replace the ones that were dropped.' if done > planned else ''
        _mark(build, step, 'running', f'{done} of {max(done, planned)} written, {verified} kept.{extra}{ON_CPU if place.get("moved") else ""}')
        setattr(build, field, examples)
        build.result = {**build.result, 'dimensions': dimensions}
        _store(build, [field, 'result'])

    def stop():
        if _cancelled(build) or pause():
            stopped.append(True)
        return bool(stopped)

    done = getattr(build, field)
    try:
        chat = chat_with(ctx, model, seed=build_seed(build) + seed + SEEDS_PER_EXAMPLE * len(done), place=place, beat=lambda: _renew(build))
        written = teacher.write_examples(brief, chat, seed=PLAN_SEED + seed, progress=progress, cancelled=stop,
                                         dimensions=build.result.get('dimensions'), done=done, taken=taken)
    except teacher.TeacherError as exc:
        raise StepError(str(exc)) from None
    setattr(build, field, written['examples'])
    if (build.teacher_choice or {}).get('where') == teachers.THIS_COMPUTER:
        sent.used_model(build, model)
    return not stopped


def _check_labels(brief, examples, warning):
    """Stop before spending time on a lopsided set: training on it teaches one answer to everything."""
    short = teacher.short_labels(brief, examples)
    if short:
        counts = ', '.join(f'{label}: {count}' for label, count in short.items())
        least = teacher.least_per_label(brief)
        raise StepError(f'Too few examples passed review for some labels ({counts}; at least {least} each are needed). A model trained on '
                        f'these would give the same answer to everything. Connect a stronger teacher model, or describe how the labels differ. {warning}'.strip())


def step_test(build, ctx):
    """The blind test, before anything else: only its own cases, so a person can check them minutes after the start."""
    if build.source:
        hold_out_own(build)
        return
    brief = {**brief_for(build.spec), 'count': build.spec['test_cases'], 'test': 0, 'fill': True}
    if not _write(build, ctx, 'test', 'test_examples', brief, seed=TEST_SEED):
        return
    warning = build.result.get('teacher_warning', '')
    _check_labels(brief, build.test_examples, warning)
    kept = [e for e in build.test_examples if e['status'] == 'verified'][:brief['count']]
    if not kept:
        raise StepError('No case for the blind test passed review. Try a stronger teacher model or a clearer description.')
    build.test_cases = blind_test.numbered([{'input': e['input'], 'expected': e['answer'], 'target': e['target'], 'author': 'teacher'} for e in kept])
    short = '' if len(kept) >= DECISIVE_CASES else f' Fewer than {DECISIVE_CASES} cases cannot show which model is better.'
    _next(build, 'test', note=f'{len(kept)} cases, from {len(build.test_examples)} written. {warning}'.strip() + short)


def _another_test_is_due(build):
    """Whether a build that started later still needs its test, which a person may be waiting for at the computer."""
    return ModelBuild.all_objects.filter(status__in=('queued', 'running'), step='test').exclude(pk=build.pk).exists()


def _written(build, state, note):
    """Close the writing step, which may run ahead while the test still waits for a person."""
    if build.step == 'write':
        _next(build, 'write', state, note)
    else:
        _mark(build, 'write', state, f'{note} Training starts once the blind test is approved.')


def fill_gaps(build, ctx):
    """The writing step of a build from the person's own rows: only training rows, only for what is short.

    The rows stay here, and so do the test cases: a written message too close to one is thrown away, and the teacher never sees either."""
    wanted = (build.result.get('split') or {}).get('fill') or {}
    next_rows = build.result.get('rows')  # a next version: the rows its plan showed
    if not wanted:
        enough = 'your own examples are' if next_rows is None else 'the earlier rows and the fixes are'
        _written(build, 'skipped', f'Not needed: {enough} enough to train on, so no teacher model was used.')
        return
    rows = [row['input'] for row in (own_rows(build)['rows'] if next_rows is None else next_rows)]
    if _write(build, ctx, 'write', 'examples', fill_brief(build.spec, wanted), seed=0, pause=lambda: _another_test_is_due(build),
              taken=lambda: [*rows, *fixed_tests.kept_apart(ModelBuild.all_objects.get(pk=build.pk))]):
        finish_filling(build, wanted, build.result.get('teacher_warning', ''))


def step_write(build, ctx):
    if build.source or 'rows' in build.result:
        fill_gaps(build, ctx)
        return
    apart = _tests_first(build)  # older builds write the blind test's examples here too
    brief = brief_for(build.spec)
    if apart:
        brief = {**brief, 'count': build.spec['examples'], 'test': 0}

    def taken():
        return fixed_tests.kept_apart(ModelBuild.all_objects.get(pk=build.pk)) if apart else ()

    if not _write(build, ctx, 'write', 'examples', brief, seed=0, taken=taken, pause=(lambda: _another_test_is_due(build)) if apart else (lambda: False)):
        return  # cancelled, or another build's test goes first; this one carries on after it
    warning = build.result.get('teacher_warning', '')
    kept = [e for e in build.examples if e['status'] == 'verified']
    if len(kept) < 8:
        raise StepError(f'Only {len(kept)} examples passed review; at least 8 are needed. Try a stronger teacher model or a clearer description.')
    _check_labels(brief, build.examples, warning)
    note = f'{len(kept)} of {len(build.examples)} examples passed both reviewers. {warning}'.strip()
    if apart:
        train = teacher.balanced(kept) if brief['mode'] == 'label' else kept
        for example in build.examples:
            example['split'] = 'train' if any(example is t for t in train) else 'dropped'
    _written(build, 'done', note)


def _tests_first(build):
    return any(item['id'] == 'test' for item in build.steps)


def keep_test_apart(build):
    """Take training examples that repeat a blind case out of training: people may have corrected or added cases since
    they were written, and a fixed test of an earlier build may score this model again. Returns how many were taken out."""
    cases, count = fixed_tests.kept_apart(build), 0
    known = Copies([*cases, *(example['input'] for example in build.examples)])
    for example in build.examples:
        if example.get('split') == 'train' and any(known.repeats(example['input'], case) for case in cases):
            example['split'], count = 'dropped', count + 1
    return count


def test_ready_at(build):
    """When the blind test is expected to be ready for a person, while it is being written; None otherwise."""
    if build.step != 'test' or build.status not in ('queued', 'running') or not _tests_first(build):
        return None
    now, planned = timezone.now(), build.spec['test_cases']
    started = parse_datetime(_step(build, 'test')['started_at'] or '') if _step(build, 'test')['started_at'] else None
    done = len(build.test_examples)
    kept = sum(e['status'] == 'verified' for e in build.test_examples)
    if started and done >= 5 and kept:  # enough to go by this build's own pace, dropped cases included
        return now + (now - started) * max(0, planned - kept) / kept
    minutes = (build.plan.get('writing') or {}).get('test_minutes') or [planned / 6, planned / 3]
    return max(now, (started or now) + timedelta(minutes=minutes[1]))


def finish_filling(build, wanted, warning):
    """Close the writing step of a build from the person's own rows, or stop it when a label still has almost nothing to learn from."""
    kept = {target: sum(e['status'] == 'verified' and e['target'] == target for e in build.examples) for target in wanted}
    bare = {} if 'rows' in build.result else {target: own_data.TRAIN_MINIMUM - n + kept[target] for target, n in wanted.items()}
    bare = {target: n for target, n in bare.items() if n < (own_data.TRAIN_MINIMUM if target == 'help' else 2)}
    if bare:
        counts = ', '.join(f'{target}: {n}' for target, n in bare.items() if target != 'help')
        raise StepError(f'Too few rows to train on{f" for some labels ({counts})" if counts else ""}, even with what the teacher model wrote. '
                        f'Add your own rows, or use a stronger teacher model. {warning}'.strip())
    for example in build.examples:
        example['split'] = 'train' if example['status'] == 'verified' else 'dropped'
    build.result = {**build.result, 'split': {**build.result['split'], 'teacher': sum(kept.values())}}
    _written(build, 'done', f'The teacher model wrote {sum(kept.values())} training rows for what was short. None are in the blind test. {warning}'.strip())


@contextmanager
def acting_for(build):
    """Read as this build's workspace and project. One runner serves every workspace, and the last build's must not linger.

    Keep it around single reads: views imported inside it would be tied to this one workspace."""
    before = get_active_tenant(), get_active_project()
    set_active_tenant(build.tenant_id)
    set_active_project(build.project_id)
    try:
        yield
    finally:
        set_active_tenant(before[0])
        set_active_project(before[1])


def own_rows(build, asked=None):
    """The rows of the exact dataset version this build was started from, examined for its spec."""
    from modelanvil.api.resource_inspection import prepared_manifest
    from modelanvil.runners.training.managed import guided_tokenizer
    revision = build.source_revision
    if revision is None or revision.manifest_digest != build.source.get('manifest_digest'):
        raise StepError('The version of the examples this build was started from is no longer available.')
    try:
        with acting_for(build):
            prepared = prepared_manifest(revision)
    except (ValueError, OSError) as exc:
        raise StepError(f'The examples could not be read. {exc if isinstance(exc, ValueError) else ""}'.strip()) from None
    return own_data.examine(prepared, build.spec, guided_tokenizer(), asked=asked)


def hold_out_own(build):
    """Set the blind test aside from the person's rows. Every case is one of their rows; the teacher's are never in it.

    A build started on an approved test keeps that test: its rows are all for training, without those the test asks."""
    fixed = build.test_version  # only a build started on a test has one this early; others get theirs at the approval
    seen = own_rows(build, fixed_tests.kept_apart(build) if fixed else None)
    stop = next((item for item in own_data.checks(seen, build.spec) if item['severity'] == 'blocking'), None)
    if stop:
        raise StepError(stop['message'])
    sorting = build.spec['task'] in own_data.SORTING
    if not fixed:
        build.test_cases = blind_test.numbered([{'input': row['input'], 'expected': row['answer'], 'target': row['answer'] if sorting else 'help', 'author': 'person',
                             'row': row['row']} for row in seen['test']])
    split = {**seen['split'], 'teacher': 0, 'fill': seen['fill']}
    build.result = {**build.result, 'split': split, 'split_rows': {side: [row['id'] for row in seen[side]] for side in ('train', 'test')}}
    dropped = sum(split['dropped'].values())
    left_out = f' {dropped} left out.' if dropped else ''
    if fixed:
        _next(build, 'test', note=f'{_uses(fixed)} {split["train"]} of your {split["file_rows"]} rows are for training.{left_out}')
        return
    short = '' if split['test'] >= DECISIVE_CASES else f' Fewer than {DECISIVE_CASES} cases cannot show which model is better.'
    _next(build, 'test', note=f'{split["test"]} of your {split["file_rows"]} rows set aside for the blind test; {split["train"]} for training.{left_out}{short}')


def own_training_rows(build):
    """``(train, repeated)``: the person's rows chosen for training, without those that repeat a case of any test of this model.

    The rest of such a row's group stays out with it, as when the test was set aside. A person may have corrected or added cases since the split, and an earlier build of this model may have been tested on a row."""
    chosen = set(build.result['split_rows']['train'])
    rows = [row for row in own_rows(build)['rows'] if row['id'] in chosen]
    repeats = own_data.repeating(rows, fixed_tests.kept_apart(build))
    tested = {row['group'] for row in rows if row['row'] in repeats}
    return [row for row in rows if row['group'] not in tested], [row for row in rows if row['group'] in tested]


def link_source(build, source):
    """Record which dataset version the training dataset was made from, so passports and lineage can say so."""
    from modelanvil.artifacts.models import DatasetRevision, LineageEdge
    made = DatasetRevision.all_objects.filter(pk=build.dataset_revision, tenant_id=build.tenant_id).first()
    if made and made.manifest_artifact_id and source.manifest_artifact_id:
        LineageEdge.all_objects.get_or_create(tenant_id=build.tenant_id, parent_artifact=source.manifest_artifact,
                                              child_artifact=made.manifest_artifact, relation='build_training_rows',
                                              defaults={'detail': {'build_id': str(build.build_id)}})


def writing_pace(project_id):
    """Seconds of work per example in this project's latest build that wrote its examples, or None.

    Builds from before working time was counted give the time between start and finish, waiting included."""
    for build in ModelBuild.objects.filter(project_id=project_id).order_by('-created_at')[:10]:
        step = next((s for s in build.steps if s['id'] == 'write' and s['state'] == 'done'), None)
        started, finished = (parse_datetime(step[key] or '') for key in ('started_at', 'finished_at')) if step else (None, None)
        worked = (build.work.get('seconds') or {}).get('write')
        if step and worked and build.examples:
            return max(0.1, worked / len(build.examples))
        if started and finished and build.examples:
            return max(0.1, (finished - started).total_seconds() / len(build.examples))
    return None


def step_hold_out(build, ctx):
    brief = brief_for(build.spec)
    train, test = teacher.split_planned(build.examples, brief) if brief['test'] else teacher.hold_out(build.examples)
    train = teacher.balanced(train) if build.spec['task'] in ('classification', 'guardrail') else train
    for example in build.examples:
        example['split'] = 'test' if any(example is t for t in test) else 'train' if any(example is t for t in train) else 'dropped'
    build.test_cases = blind_test.numbered([{'input': e['input'], 'expected': e['answer'], 'target': e['target'], 'author': 'teacher'} for e in test])
    short = '' if len(test) >= DECISIVE_CASES else f' Fewer than {DECISIVE_CASES} cases cannot show which model is better.'
    _next(build, 'hold_out', note=f'{len(test)} examples set aside for the blind test; {len(train)} for training.{short}')


def step_approve(build, ctx):
    if build.review == 'skip':
        _next(build, 'approve', 'skipped', 'The test was approved before.' if build.test_version_id else 'Review was skipped when the build started.')
    elif build.approved_at:
        approve(build)
    else:
        _mark(build, 'approve', 'waiting', 'Check the blind test cases, then approve.' + (' Training examples are written meanwhile.' if _tests_first(build) else ''))
        build.status = 'waiting'


def training_data(build, ctx, kind, content):
    """``(revision id, rows)`` of the dataset this build trains on, uploaded once.

    Dataset names are unique in a workspace. The name carries the build's id, so building the same thing twice works, and
    a build that was stopped between the upload and saving its result finds its dataset instead of tripping over the name."""
    from modelanvil.agent_access import tools
    from modelanvil.artifacts.models import Dataset, DatasetRevision
    digest = hashlib.sha256(content.encode()).hexdigest()[:8]
    ending = f' ({kind}, build {build.build_id.hex[-8:]}-{digest})'
    names = (f'{build.name}{ending}' + (f' {number}' if number > 1 else '') for number in itertools.count(1))
    for name in names:
        dataset = Dataset.all_objects.filter(tenant_id=build.tenant_id, name=name).first()
        if dataset is None:
            uploaded = tools.upload_dataset(ctx, {'name': name, 'content': content, 'validation_percent': 10, 'test_percent': 0})
            return uploaded['revision']['id'], uploaded['revision'].get('row_count')
        ready = dataset.revisions.filter(state=DatasetRevision.State.PUBLISHED, project_id=build.project_id).first()
        if ready:
            return ready.pk, ready.row_count
        # Stopped before the data was prepared: leave that empty dataset and use the next name.


def step_train(build, ctx):
    from modelanvil.agent_access import tools
    from modelanvil.agent_access.tools import ToolError
    try:
        if not build.dataset_revision:
            removed = keep_test_apart(build)
            train = [e for e in build.examples if e.get('split') == 'train']
            content = teacher.training_jsonl(train)
            if build.source:
                rows, repeated = own_training_rows(build)
                removed += len(repeated)
                if repeated:
                    split = build.result['split']
                    build.result = {**build.result, 'split': {**split, 'train': len(rows), 'dropped': {**split['dropped'], 'repeats_test': split['dropped'].get('repeats_test', 0) + len(repeated)}}}
                build.result = {**build.result, 'split': {**build.result['split'], 'teacher': len(train)}}
                train, content = [*rows, *train], own_data.training_records(rows, train, bool((build.source_revision.metadata or {}).get('row_sources')))
            trained_on = build.source_revision
            if 'rows' in build.result:
                from modelanvil.artifacts.models import DatasetRevision
                from modelanvil.builds import next_version
                trained_on = DatasetRevision.all_objects.filter(pk=build.previous.dataset_revision, tenant_id=build.tenant_id).first() if build.previous_id else None
                rows, repeated = next_version.training_rows(build)
                removed += repeated
                content = own_data.training_records(rows, train, bool(((trained_on.metadata if trained_on else None) or {}).get('row_sources')))
                build.result = {**build.result, 'split': {**build.result['split'], 'train': len(rows), 'teacher': len(train)}}
                train = [*rows, *train]
            if removed:
                build.result = {**build.result, 'kept_out_of_training': removed}
            if len(train) < 8:
                raise StepError(f'Only {len(train)} training examples are left after taking out {removed} that repeat a blind test case; at least 8 are needed.')
            earlier = ((trained_on.metadata or {}).get('row_sources') or {}).get('teachers', []) if trained_on else []
            with row_sources.declared(teachers.writer(build), *earlier):
                build.dataset_revision, count = training_data(build, ctx, 'training rows' if build.source or 'rows' in build.result else 'teacher examples', content)
            if trained_on:
                link_source(build, trained_on)
            _mark(build, 'train', 'running', f'{count} examples are ready.'
                  + (f' {removed} that repeated a blind test case were left out.' if removed else ''))
            return
        if not build.training_run:
            wait_for_disk(build, 'train')
            started = tools.start_fine_tune(ctx, {'dataset_revision': build.dataset_revision})
            build.training_run = str(started['run']['run_id'])
            _mark(build, 'train', 'running', f'Training queued: {started["steps"]} steps.')
            return
        run = tools.get_training_run(ctx, {'run_id': build.training_run})
    except ToolError as exc:
        if is_busy(exc):
            raise Paused from None
        raise StepError(exc.message) from None
    status = run.get('status')
    build.in_line = status == 'queued'  # the computer is still training something else, so this is waiting
    if status == 'completed':
        trained, base = trained_models(build)
        sent.used_model(build, base)
        build.output_version = homes.trained_version(build.tenant_id, trained)
        build.result = {**build.result, 'trained_model': trained, 'base_model': base,
                        'training_loss': run.get('latest_loss'), 'training_steps': run.get('total_steps')}
        _next(build, 'train', note=f'Finished {run.get("total_steps")} steps.')
    elif status in ('failed', 'cancelled'):
        raise StepError(f'The training {status}. Open it for the reason.')
    else:
        _mark(build, 'train', 'running', f'Step {run.get("current_step") or 0} of {run.get("total_steps") or "?"}.')


def stop_training(build):
    """Cancel the build's training run, if one is still going. Left alone, its job would keep the computer busy and
    even carry on after a restart, for a model nobody will use."""
    from modelanvil.runners.models import TrainingRun
    from modelanvil.runners.training.registry import cancel_run
    if not build.training_run:
        return
    run = TrainingRun.all_objects.filter(tenant_id=build.tenant_id, run_id=build.training_run).first()
    if run is None or run.status in ('completed', 'failed', 'cancelled'):
        return
    try:
        cancel_run(run)
    except ValueError:
        pass  # its job ended a moment ago, so there is nothing left to stop


def trained_models(build):
    """(trained, base) model version ids of the build's finished training run."""
    from modelanvil.runners.models import TrainingRun
    record = (TrainingRun.all_objects.select_related('output_model_version', 'base_model_version')
              .filter(tenant_id=build.tenant_id, run_id=build.training_run).first())
    if record is None or record.output_model_version is None or record.base_model_version is None:
        raise StepError('Training finished without a model to score.')
    return str(record.output_model_version.model_version_id), str(record.base_model_version.model_version_id)


def verdict(cases):
    """The shared outcome (core/decision_report.py) for a build's scored blind test, with every model's score.

    A next version is judged against the earlier version that answered the same cases (``compared``); how it did against
    the base model stays beside it as ``against_base``."""
    total = len(cases)
    sides = {side: [bool(c[f'{side}_passed']) for c in cases] for side in ('base', 'trained', 'compared')
             if side != 'compared' or (cases and all('compared_passed' in c for c in cases))}
    scores = {}
    for side, passed in sides.items():
        scores.update({f'{side}_passed': sum(passed), f'{side}_score': round(sum(passed) / total, 3) if total else None})
    first = judge(sides['trained'], sides['base'])
    if 'compared' not in sides:
        return {**first, **scores}
    return {**judge(sides['trained'], sides['compared']), **scores, 'against_base': first}


def evaluation_of(build):
    """The build's blind-test summary, or None: outcome, both scores with their ranges, and who wrote the test.

    Worked out from the saved cases each time, so a build that finished under an older rule reads the same as a new one."""
    result = build.result or {}
    saved = result.get('evaluation')
    if not saved:
        return None
    cases = result.get('cases') or []
    if cases:
        summary = {**saved, **verdict(cases)}
    else:
        summary = {**saved, **judge_counts(saved.get('wins', 0), saved.get('losses', 0), saved['cases'])}
    total = summary['cases']
    ranges = {f'{side}_range': wilson_interval(summary[f'{side}_passed'], total) if total else None
              for side in ('base', 'trained', 'compared') if f'{side}_passed' in summary}
    return {**summary, 'against': 'base', **against(result), 'reason': explain(summary), **ranges, **test_authors(cases)}


def against(result):
    """``{'against', 'against_version'}`` of a next version's result, or nothing for a build judged against the base model."""
    compared = result.get('compared') or {}
    return {'against': compared['kind'], 'against_version': compared['version']} if compared.get('model') else {}


def test_authors(cases):
    """Who wrote the blind cases. Builds saved before this was recorded say unknown instead of guessing."""
    counts = {author: sum(c.get('author') == author for c in cases) for author in ('teacher', 'person')}
    if not cases or sum(counts.values()) != len(cases):
        return {'test_author': 'unknown', 'test_authors': None}
    return {'test_author': 'both' if all(counts.values()) else 'teacher' if counts['teacher'] else 'person', 'test_authors': counts}


def versus_short(summary):
    return f'version {summary["against_version"]}' if summary['against_version'] else OPPONENTS[summary['against']]


def outcome_words(summary):
    words, other = OUTCOME_WORDS[summary['outcome']], OPPONENTS[summary.get('against', 'base')]
    return words.replace(OPPONENTS['base'], other)


def evaluation_note(summary):
    if summary.get('against', 'base') != 'base':
        return (f'{outcome_words(summary)}: {summary["trained_passed"]} of {summary["cases"]} passed, {versus_short(summary)} '
                f'{summary["compared_passed"]}, base model {summary["base_passed"]}. {summary["wins"]} newly right, {summary["losses"]} newly wrong.')
    return (f'{OUTCOME_WORDS[summary["outcome"]]}: {summary["trained_passed"]} of {summary["cases"]} passed, base model {summary["base_passed"]} '
            '(the base model was given the instructions; yours got the bare message).')


def answer_tokens(cases):
    """Room for the longest expected answer (about 3 characters a token, doubled), so JSON and chat replies are not cut off."""
    longest = max((len(str(case.get('expected') or '')) for case in cases), default=0)
    return min(256, max(64, 2 * math.ceil(longest / 3)))  # 256 is the most a chat call accepts


def request_settings(cases):
    """How the blind test asked the trained model: the bare message, no variation, room for the longest answer.
    The model's page and the code people copy into their apps ask the same way, so an answer there is the answer that was scored."""
    return {'temperature': 0.0, 'max_tokens': answer_tokens(cases)}


def build_seed(build):
    return zlib.crc32(str(build.build_id).encode())


def base_instructions(spec):
    """What the base model is told on the blind test. The trained model gets the bare message, as it will in use;
    the base model gets the job spelled out, so the verdict answers "is training worth it over prompting?"."""
    brief = brief_for(spec)
    if brief['mode'] == 'label':
        return (f'Sort the user\'s message into exactly one of these labels: {", ".join(brief["labels"])}. '
                'Reply with the label only, nothing else.')
    parts = [f'You are an assistant with this job: {brief["task"].strip()}']
    if brief.get('rules', '').strip():
        parts.append(f'Follow these rules exactly:\n{brief["rules"].strip()}')
    return '\n\n'.join(parts)


def measured_speed(build, timings, device):
    """How long the trained model took on the blind test, beside the speed that was asked for."""
    from modelanvil.runners.training.hardware import cpu_brand
    return {'requested_ms': build.spec['latency_ms'], 'median_ms': max(1, round(median(timings) * 1000)), 'answers': len(timings),
            'computer': cpu_brand() or 'this computer', 'device': device or 'cpu'}


def finish_preview(build, answers):
    """Replies and extraction: keep both answers for a person to compare. No score, verdict or percentage is stored."""
    from modelanvil.runners.model_spec import PREVIEW_REASON
    cases = [{**case, **{f'{side}_answer': reply for side, reply in zip(answers, replies, strict=True)}}
             for case, *replies in zip(build.test_cases, *answers.values(), strict=True)]
    build.result = {**build.result, 'cases': cases, 'preview': {'cases': len(cases), 'reason': PREVIEW_REASON[build.spec['task']]}}
    _next(build, 'evaluate', note=f'{"All three" if "compared" in answers else "Both"} models answered {len(cases)} test cases. Compare the answers; a preview gets no score.')


def step_evaluate(build, ctx):
    from modelanvil.runners.model_spec import is_preview
    trained, base = build.result.get('trained_model'), build.result.get('base_model')
    if not trained or not base:
        raise StepError('The trained or base model is missing, so the blind test cannot run.')
    if not build.result.get('answers'):
        wait_for_disk(build, 'evaluate')
    compared, learned = opponent(build), build.result.get('fixes') or []
    limit = answer_tokens([*build.test_cases, *({'expected': fix['answer']} for fix in learned)])
    instructions = base_instructions(build.spec)
    # Both models answer on the same device, also when a restart comes between their answers.
    moved = bool(build.result.get('answers_on_cpu'))
    place = {'device': None if moved else gpu_for(ctx, base, trained), 'moved': moved}
    timings = list(build.result.get('answer_seconds') or [])
    prompts = [[{'role': 'user', 'content': case['input']}] for case in build.test_cases]
    system = {'role': 'system', 'content': instructions}
    # One model at a time, all its answers in a row: each model is loaded once instead of once per question. Every version gets
    # the bare message, as in use. The corrections a version learned are asked last and never count in the blind test.
    questions = [('base', base, 'Base model', [[system, *prompt] for prompt in prompts])]
    if compared:
        questions.append(('compared', compared['model'], f'Version {compared["version"]}' if compared['version'] else 'The live version', prompts))
    questions.append(('trained', trained, 'Your model', prompts))
    if learned:
        questions.append(('learned', trained, 'Your model, on the corrections it learned', [[{'role': 'user', 'content': fix['input']}] for fix in learned]))
    sides = [(side, title, messages, chat_with(ctx, model, place=place, beat=lambda: _renew(build), timings=timings if side == 'trained' else None))
             for side, model, title, messages in questions]
    answers = {**{side: [] for side, *_ in sides}, **(build.result.get('answers') or {})}
    while unfinished := next((side for side in sides if len(answers[side[0]]) < len(side[2])), None):
        side, title, messages, ask = unfinished
        reply = ask(messages[len(answers[side])], limit, 0.0)
        if place['moved'] and not moved:
            # Answers from the GPU can't be compared with answers from the CPU, so every model starts over there.
            moved, answers = True, {side: [] for side, *_ in sides}
            timings.clear()
        else:
            answers[side].append(reply)
        _mark(build, 'evaluate', 'running', f'{title}: {len(answers[side])} of {len(messages)} {"answered" if side == "learned" else "test cases answered"}.{ON_CPU if moved else ""}')
        build.result = {**build.result, 'answers': answers, 'answers_on_cpu': moved, 'answer_seconds': timings}
        build.save(update_fields=['result', 'steps', 'updated_at'])
    for key in ('answers', 'answers_on_cpu', 'answer_seconds'):
        build.result.pop(key, None)
    if build.spec.get('latency_ms') and timings:
        build.result = {**build.result, 'speed': measured_speed(build, timings, place['device'])}
    learned_answers, unscored = answers.pop('learned', []), is_preview(build.spec['task'])
    if learned:
        rows = [{**fix, **scored(build.spec, fix['answer'], {'trained': reply}, unscored)} for fix, reply in zip(learned, learned_answers, strict=True)]
        build.result = {**build.result, 'learned': {'asked': len(rows), 'right': None if unscored else sum(row['trained_passed'] for row in rows), 'cases': rows}}
    if unscored:
        finish_preview(build, answers)
        return
    cases = [{**case, **scored(build.spec, case['expected'], dict(zip(answers, replies, strict=True)))}
             for case, *replies in zip(build.test_cases, *answers.values(), strict=True)]
    build.result = {**build.result, 'evaluation': {**verdict(cases), 'base_instructions': instructions}, 'cases': cases}
    build.result.pop('comparing_again', None)
    _next(build, 'evaluate', note=evaluation_note(evaluation_of(build)))


def scored(spec, expected, answers, unscored=False):
    """Each model's answer to one question with whether it passed; only the answers for a job that gets no score."""
    from modelanvil.runners.task_metrics import score
    row = {}
    for side, answer in answers.items():
        row[f'{side}_answer'] = answer
        if not unscored:
            value, passed = score(answer, expected, spec['metric'], scorer_config(spec))
            row.update({f'{side}_passed': bool(passed), f'{side}_score': value})
    return row


def opponent(build):
    """The earlier version a next version is compared with, ``{'kind', 'model', 'version'}``, or None for a first version.

    When that model was deleted since, the base model is the comparison that is left, and the result says so."""
    from modelanvil.runners.models import ModelVersion
    compared = build.result.get('compared') or {}
    if compared.get('model') and not ModelVersion.all_objects.filter(tenant_id=build.tenant_id, model_version_id=compared['model']).exists():
        build.result = {**build.result, 'compared': {**compared, 'model': None, 'missing': True}}
        if 'answers' in build.result:
            build.result['answers'] = {side: rows for side, rows in build.result['answers'].items() if side != 'compared'}
    return build.result['compared'] if (build.result.get('compared') or {}).get('model') else None


def step_package(build, ctx):
    _next(build, 'package', 'skipped', 'It answers from this computer as trained. Export a smaller file from Models when you need one for another device.')


def step_deploy(build, ctx):
    from modelanvil.agent_access import tools
    from modelanvil.agent_access.tools import ToolError
    from modelanvil.runners.model_spec import is_preview
    if build.result.get('compared'):  # whatever the policy says and whoever started it
        _next(build, 'deploy', 'skipped', f'Version {build.version} is ready to try. It goes live only when a person chooses it.')
        return
    if is_preview(build.spec['task']):
        _next(build, 'deploy', 'skipped', 'Not live: this job is a preview, so the build never puts it live. Compare the answers, then make it live if you like them.')
        return
    outcome = (evaluation_of(build) or {}).get('outcome')
    if outcome != BETTER:
        _next(build, 'deploy', 'skipped', HELD_BACK.get(outcome, HELD_BACK[NO_CLEAR_DIFFERENCE]))
        return
    if build.deploy_policy == 'never':
        _next(build, 'deploy', 'skipped', 'Not live. Your apps get it only when a person chooses it.')
        return
    try:
        name = homes.serving_name(build.model)
    except homes.NameTaken as exc:
        _next(build, 'deploy', 'skipped', f'Not live: {exc}')
        return
    if not _serving(build, name):  # a runner that stopped right after deploying does not deploy, or say so in the history, twice
        try:
            tools.deploy_model(ctx, {'name': name, 'model_version': build.result['trained_model'], **request_settings(build.test_cases)})
        except ToolError as exc:
            raise StepError(exc.message) from None
    build.result = {**build.result, 'deployment': name}
    _next(build, 'deploy', note=f'Serving as "{name}". The previous version stays one click away.')


def _serving(build, name):
    """Whether this name already serves the model it trained."""
    from modelanvil.runners.models import ModelDeployment
    served = ModelDeployment.all_objects.filter(tenant_id=build.tenant_id, project_id=build.project_id, name=name).select_related('model_version').first()
    return served is not None and str(served.model_version.model_version_id) == build.result['trained_model']


def build_of(run):
    """The build that started this training run, looked up inside the run's own workspace, or None."""
    return ModelBuild.all_objects.filter(tenant_id=run.tenant_id, training_run=str(run.run_id)).order_by('-created_at').first()


def maker(version):
    """The build that made this model, or None."""
    from modelanvil.runners.models import TrainingRun
    run = TrainingRun.all_objects.filter(tenant_id=version.tenant_id, output_model_version=version).order_by('-created_at').first()
    return build_of(run) if run else None


def unproven_outcome(build):
    """The blind-test outcome of a build (or None) when its model was not shown to be better, or ''.

    Deploying such a model is a person's choice, and the deployment history says so."""
    outcome = (evaluation_of(build) or {}).get('outcome') if build else None
    return outcome if outcome and outcome != BETTER else ''


def use_anyway(build, *, actor):
    """Serve a finished build that was held back, because a person chose to. The outcome stays on record."""
    from modelanvil.runners import deployments
    from modelanvil.runners.capabilities import model_capabilities
    from modelanvil.runners.models import ModelVersion
    outcome = (evaluation_of(build) or {}).get('outcome')
    version = ModelVersion.all_objects.select_related('model').filter(
        tenant_id=build.tenant_id, model_version_id=build.result.get('trained_model')).first()
    if version is None:
        raise ValueError('The trained model is no longer in this project.')
    chat = model_capabilities(version)['chat']
    if not chat['eligible']:
        raise ValueError(f'This model cannot answer chat requests yet: {chat["reason"]}')
    name = homes.serving_name(build.model)
    item, _ = deployments.deploy(tenant=build.tenant_id, project=build.project, name=name, version=version, actor=actor,
                                 unproven=outcome if outcome != BETTER else '', **request_settings(build.test_cases))
    build.result = {**build.result, 'deployment': name, 'used_anyway': outcome}
    _mark(build, 'deploy', 'done', f'Serving as "{name}" because a person chose to. Blind test: {OUTCOME_WORDS[outcome].lower()}.')
    build.save(update_fields=['result', 'steps', 'updated_at'])
    return item


RUN = {'test': step_test, 'write': step_write, 'hold_out': step_hold_out, 'approve': step_approve, 'train': step_train,
       'evaluate': step_evaluate, 'package': step_package, 'deploy': step_deploy}


# ---------------------------------------------------------------------------
# Driving builds
# ---------------------------------------------------------------------------

def resume(build, *, key):
    """Carry a failed build on from the step that failed, with everything the earlier steps made. ``key`` is its new key."""
    build.agent_key = key
    if build.step == 'train':
        build.training_run = ''  # the failed run stays on Fine-tune; the dataset is used again
    build.status, build.error, build.finished_at, build.claimed_until = 'running', '', None, None
    for item in build.steps:
        if item['id'] == build.step or item['state'] == 'failed':  # examples written ahead can fail while the test waits
            item.update(state='pending', note='', started_at=None, finished_at=None)
    build.save()


def claimed(build, now):
    """Whether someone is working on a build. A claim further ahead than any can be was made before the clock was set back."""
    return bool(build.claimed_until and now < build.claimed_until <= now + CLAIM)


def claim(build_pk, *, heavy=True):
    """Take a build for one unit of work, or None when it is finished, busy elsewhere, or (heavy=False) on a slow step."""
    now = timezone.now()
    with transaction.atomic():
        build = ModelBuild.all_objects.select_for_update().filter(pk=build_pk).first()
        if build is None or build.status not in ACTIVE or claimed(build, now):
            return None
        step = work_step(build)
        if step is None or (not heavy and step in HEAVY):
            return None
        build.claimed_until = now + CLAIM
        if build.status == 'queued':
            # Said before the first model call returns: listing and loading models can take a while.
            build.status, build.started_at = 'running', build.started_at or now
            _step(build, build.step).update(state='running', note='Getting the teacher model ready.', started_at=now.isoformat())
            build.save(update_fields=['claimed_until', 'status', 'started_at', 'steps', 'updated_at'])
        else:
            build.save(update_fields=['claimed_until'])
        return build


def stalled(build):
    """Whether a build is waiting for a runner that is not there: nothing claims it and nothing else is being worked on."""
    now = timezone.now()
    if build.status not in ('queued', 'running') or build.step not in HEAVY or build.updated_at > now - STALLED_AFTER:
        return False
    # One runner takes builds in turn, so a build can wait hours behind another one that is moving.
    return not ModelBuild.all_objects.filter(status__in=ACTIVE, claimed_until__gt=now, claimed_until__lte=now + CLAIM).exists()


def paused_since(build):
    """When a build started waiting for a busy computer, or None while it is not waiting for one."""
    return parse_datetime(_step(build, work_step(build) or build.step).get('paused_at') or '')


def needs_awake(build, now):
    """Whether a build is working. One that waits for a person, or for a computer that stays busy, lets it sleep.

    A build can wait for a person while its training examples are still being written."""
    since = paused_since(build)
    return build.status in ACTIVE and work_step(build) is not None and not (since and now - since > LONG_PAUSE)


def keep_awake():
    """Hold the computer awake while any build is working and let go when none is. Called around every pass."""
    now = timezone.now()
    working = [b.pk for b in ModelBuild.all_objects.filter(status__in=ACTIVE).only('pk', 'status', 'step', 'steps', 'approved_at') if needs_awake(b, now)]
    if working:
        state = stay_awake.builds.hold()
        ModelBuild.all_objects.filter(pk__in=working).update(awake={'state': state, 'at': now.isoformat()})
    else:
        stay_awake.builds.release()


def awake_state(build):
    """What to tell the person about sleep: on, unsupported, released (the build is waiting), or None when nobody knows."""
    now = timezone.now()
    if build.status not in ACTIVE:
        return None
    if not needs_awake(build, now):
        return stay_awake.RELEASED
    said_at = parse_datetime((build.awake or {}).get('at') or '')
    # The runner says so again before every question it asks, so an old answer is from a runner that is gone.
    return build.awake.get('state') if said_at and now - said_at < CLAIM else None


def advance(build_pk, *, heavy=True):
    """Run one unit of work on a build. Returns the build after it, or None when nothing was done."""
    from modelanvil.agent_access.tools import ToolError
    from modelanvil.runners.external_inference import only_target
    from modelanvil.runners.inference import keep_loaded
    build = claim(build_pk, heavy=heavy)
    if build is None:
        return None
    step = work_step(build)  # not always build.step: training examples are written while the test waits for approval
    paused = False
    build.at_work = step
    build.counted_at = work_clock()
    if step == 'train' and 'seconds' in build.work:
        _count_training(build)
    try:
        build.started_at = build.started_at or timezone.now()
        if step == build.step:
            build.status = 'running'
        extend_key(build)
        wait_for_drive(build, step)
        # The teacher and the scored models answer many questions in a row, so they stay loaded for the step.
        # Whatever a step asks for, only the connected model the person chose can be reached from here.
        with only_target(teachers.allowed_target(build), sent.recorder(build)), keep_loaded() if step in HEAVY else nullcontext():
            RUN[step](build, context_for(build))
    except (KeyboardInterrupt, SystemExit):
        # The runner is being stopped. Let go of the build so the next runner need not wait out the claim.
        ModelBuild.all_objects.filter(pk=build.pk).update(claimed_until=None)
        raise
    except Paused as pause:
        paused = True
        _pause(build, step, str(pause) or 'This computer is busy with another model. The build carries on by itself when it is free.')
    except Exception as exc:  # noqa: BLE001 - a crashed step fails the build with a readable reason, never leaves it stuck
        # Cancelling revokes the key, so the step in flight usually fails next; that is the cancel, not a failure.
        # It is handled below, also on a full disk: reloading the build would hide the cancel from that check.
        stopped = _cancelled(build)
        if not stopped and needs.is_full(exc):
            # Whatever the failure says, there was no room for it. Trying again when there is loses nothing.
            # Back to what was last saved: the step may have marked itself done before the write that failed.
            paused = True
            build.refresh_from_db()
            _pause(build, step, f'Waiting for disk space: the disk is full. {needs.FREE_UP} The build then carries on by itself.')
        elif not stopped and needs.files_away():
            paused = True
            build.refresh_from_db()
            _pause(build, step, 'Waiting for the drive with your model files. The build then carries on by itself.')
        elif not stopped:
            # A tool failure (an API call that was refused or errored) carries the server's own reason: show it.
            if isinstance(exc, (StepError, ToolError)):
                message = str(exc) if isinstance(exc, StepError) else f'{TITLES[step]} failed: {said(exc)}'
            else:
                log.exception('model build %s failed on %s', build.build_id, step)
                message = f'ModelAnvil hit an internal error on the "{TITLES[step]}" step.'
            _mark(build, step, 'failed', message)
            _finish(build, 'failed', message)
    if build.status != 'cancelled' and _cancelled(build):
        _mark(build, step, 'skipped', 'Cancelled.')
        _finish(build, 'cancelled')
        stop_training(build)  # the cancel may have come while this step was queueing the training
    _count(build, step)
    training = build.step == 'train' and build.status == 'running' and build.training_run and not paused and not getattr(build, 'in_line', False)
    if 'seconds' in build.work:
        build.work = {**build.work, 'at': timezone.now().isoformat() if training else None}
    build.claimed_until = None
    _store(build)
    notices.announce(build)
    # A paused build did nothing, so the runner waits its usual interval instead of coming straight back.
    return None if paused else build


def run_due(*, limit=20, heavy=True):
    """Advance every active build once. Returns how many did work."""
    done = 0
    try:
        keep_awake()
        notices.catch_up()
        active = list(ModelBuild.all_objects.filter(status__in=ACTIVE).order_by('created_at').values_list('pk', 'step')[:limit])
        # Blind tests first: a person may be waiting at the computer for one, and nobody waits for the rest.
        for pk, _ in sorted(active, key=lambda item: item[1] != 'test'):
            if advance(pk, heavy=heavy) is not None:
                done += 1
        keep_awake()  # the last working build may just have ended or started waiting for a person
    except BaseException:
        stay_awake.builds.release()  # a pass that keeps failing must not keep the computer up; the next good one asks again
        raise
    return done
