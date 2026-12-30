"""Carry a model build through its steps without clicks: blind test, approve, write, train, evaluate, package, deploy.

Each step is an ordinary public API call made in-process on behalf of the person who started the build (the same
dispatcher the agent tools use), so roles, project limits, budgets, preflight and audit all apply unchanged. The
build holds its own short-lived API key for that, created when the build starts and switched off when it ends.

``advance(build)`` does one unit of work and returns. A runner (``manage.py run_model_builds``) calls it in a loop;
reading a build also advances the cheap polling steps, so a build moves while someone is watching even without one.

What each step does is in ``steps/``, one object for each (docs/decisions/006-one-object-for-each-build-step.md). The two that
write, and the older ``hold_out``, are still here and move there next. What steps share is in files named after what they do:
``progress`` (state, claim, time, saving), ``asking`` (the API and models), ``source_rows``, ``needs`` and ``verdicts``.

The blind test is written first. While it waits for a person, the runner writes the training examples; it never trains
before the test is approved. From the moment the test is open it belongs to people, so a runner's saves
(``progress.store``) leave the test and its approval alone.
"""
from __future__ import annotations

import logging
import re
import time
from contextlib import nullcontext
from datetime import timedelta

from django.db import transaction
from django.utils import timezone
from django.utils.dateparse import parse_datetime

from modelanvil.builds.models import ACTIVE, STEPS, ModelBuild
from modelanvil import stay_awake
from modelanvil.builds import asking, blind_test, fixed_tests, keys, needs, notices, own_data, progress, sent, source_rows, teacher, teachers
from modelanvil.builds.progress import Paused, StepError
from modelanvil.builds.steps.approve import Approve
from modelanvil.builds.steps.base import Step
from modelanvil.builds.steps.deploy import Deploy
from modelanvil.builds.steps.evaluate import Evaluate
from modelanvil.builds.steps.package import Package
from modelanvil.builds.steps.train import Train
from modelanvil.core.decision_report import DECISIVE_CASES

log = logging.getLogger(__name__)
# A build that has been waiting for a busy computer this long no longer keeps it awake.
LONG_PAUSE = timedelta(minutes=30)
# An unclaimed build that a runner has not touched for this long has no runner.
STALLED_AFTER = timedelta(seconds=60)
PLAN_SEED = 7
TEST_SEED = 500_000  # keeps the blind test's plan and samples apart from the training examples'
SEEDS_PER_EXAMPLE = 10  # more sampled calls than one example can make, so a resumed run never repeats a seed


def use_version(build, version):
    """Give a new build a fixed test instead of letting the teacher write one. With review on, a person can still change it,
    which makes a new version; without, the approval it already has counts. A build from the person's own rows still has its
    test step, where it finds the rows the test already asks (``hold_out_own``)."""
    build.test_version, build.test_cases = version, fixed_tests.cases_of(version)
    if build.source:
        progress.step_of(build, 'test')['title'] = 'Use an approved blind test'
    else:
        progress.move_on(build, 'test', 'skipped', _uses(version))


def _uses(version):
    return f'Uses version {version.revision_no} of "{version.suite.name}": {version.cases_count} cases.'


def initial_steps(task, *, own=False):
    """A build's steps in order. With the person's own rows the blind test comes out of them, and only gaps are written."""
    from modelanvil.runners.model_spec import is_preview
    preview = is_preview(task)

    def title(kind):
        return (own and kind.own_title) or (preview and kind.preview_title) or kind.title
    return [{'id': step, 'title': title(KINDS[step]), 'state': 'pending', 'note': '', 'started_at': None, 'finished_at': None} for step in STEPS]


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


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def work_step(build):
    """The step there is work on, or None while nothing can be done before a person approves the test."""
    if build.status != 'waiting' or build.step != 'approve' or build.approved_at:
        return build.step
    write = next((item for item in build.steps if item['id'] == 'write'), None)
    return 'write' if write and write['state'] not in ('done', 'skipped') else None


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
        ctx = asking.context_for(build)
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
    level, needed, free = needs.shortage(needs.need_from(build, 'write' if writing else 'evaluate' if build.step == 'evaluate' else 'train', size))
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
    for wait in (asking.RETRY_SECONDS[0], None):
        try:
            with sent.asking_again(wait is None):
                _chat(ctx, model, [{'role': 'user', 'content': 'Reply with the word ready.'}], 16, 0.0)
            return
        except ToolError as exc:
            if asking.is_busy(exc):
                return  # it is answering someone else, so it works
            if wait is None:
                raise StepError(f'The teacher model {name} did not answer a test message, so this build would stop when it starts writing. '
                                f'Check its connection, or choose another teacher. It said: {asking.said(exc)}') from None
            time.sleep(wait)


def _write(build, ctx, step, field, brief, *, seed, taken=lambda: (), pause=lambda: False):
    """Let the teacher write one set of examples into ``build.<field>``, saving after each. Returns whether it is complete.

    Every finished example is saved, so a build that was paused or restarted carries on after the last one."""
    model, warning = pick_teacher(ctx, build)
    build.teacher_model = model
    if warning:
        build.result = {**build.result, 'teacher_warning': warning}
    if not build.result.get('dimensions'):
        progress.mark(build, step, 'running', 'The teacher model is planning how requests vary.')
    progress.store(build, ['teacher_model', 'result'])
    place, stopped = {'device': asking.gpu_for(ctx, model)}, []

    def show(done, examples, dimensions):
        verified = sum(e['status'] == 'verified' for e in examples)
        planned = brief['count']
        extra = ' Writing more to replace the ones that were dropped.' if done > planned else ''
        progress.mark(build, step, 'running', f'{done} of {max(done, planned)} written, {verified} kept.{extra}{asking.ON_CPU if place.get("moved") else ""}')
        setattr(build, field, examples)
        build.result = {**build.result, 'dimensions': dimensions}
        progress.store(build, [field, 'result'])

    def stop():
        if progress.cancelled(build) or pause():
            stopped.append(True)
        return bool(stopped)

    from modelanvil.runners.training.managed import guided_limit, guided_tokenizer
    # The same count that training makes, so no example passes here and stops the build there.
    fits, _ = own_data.length_check(guided_tokenizer(), brief['language'], guided_limit())
    done = getattr(build, field)
    try:
        chat = asking.chat_with(ctx, model, seed=asking.build_seed(build) + seed + SEEDS_PER_EXAMPLE * len(done), place=place, beat=lambda: progress.renew(build))
        written = teacher.write_examples(brief, chat, seed=PLAN_SEED + seed, progress=show, cancelled=stop,
                                         dimensions=build.result.get('dimensions'), done=done, taken=taken, fits=fits)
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


class WriteTest(Step):
    """The blind test, before anything else: only its own cases, so a person can check them minutes after the start."""
    id = 'test'
    title = 'Write the blind test'
    own_title = 'Set aside a blind test from your examples'
    heavy = True

    def run(self, build, ctx):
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
        progress.move_on(build, 'test', note=f'{len(kept)} cases, from {len(build.test_examples)} written. {warning}'.strip() + short)


def _another_test_is_due(build):
    """Whether a build that started later still needs its test, which a person may be waiting for at the computer."""
    return ModelBuild.all_objects.filter(status__in=('queued', 'running'), step='test').exclude(pk=build.pk).exists()


def _written(build, state, note):
    """Close the writing step, which may run ahead while the test still waits for a person."""
    if build.step == 'write':
        progress.move_on(build, 'write', state, note)
    else:
        progress.mark(build, 'write', state, f'{note} Training starts once the blind test is approved.')


def fill_gaps(build, ctx):
    """The writing step of a build from the person's own rows: only training rows, only for what is short.

    The rows stay here, and so do the test cases: a written message too close to one is thrown away, and the teacher never sees either."""
    wanted = (build.result.get('split') or {}).get('fill') or {}
    next_rows = build.result.get('rows')  # a next version: the rows its plan showed
    if not wanted:
        enough = 'your own examples are' if next_rows is None else 'the earlier rows and the fixes are'
        _written(build, 'skipped', f'Not needed: {enough} enough to train on, so no teacher model was used.')
        return
    rows = [row['input'] for row in (source_rows.examined(build)['rows'] if next_rows is None else next_rows)]
    if _write(build, ctx, 'write', 'examples', fill_brief(build.spec, wanted), seed=0, pause=lambda: _another_test_is_due(build),
              taken=lambda: [*rows, *fixed_tests.kept_apart(ModelBuild.all_objects.get(pk=build.pk))]):
        finish_filling(build, wanted, build.result.get('teacher_warning', ''))


class WriteExamples(Step):
    """Let the teacher write what the model trains on, or only what the person's own rows are short of."""
    id = 'write'
    title = 'Write training examples'
    own_title = 'Fill labels that are short'
    heavy = True

    def run(self, build, ctx):
        if build.source or 'rows' in build.result:
            fill_gaps(build, ctx)
            return
        apart = progress.tests_first(build)  # older builds write the blind test's examples here too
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


def test_ready_at(build):
    """When the blind test is expected to be ready for a person, while it is being written; None otherwise."""
    if build.step != 'test' or build.status not in ('queued', 'running') or not progress.tests_first(build):
        return None
    now, planned = timezone.now(), build.spec['test_cases']
    started = parse_datetime(progress.step_of(build, 'test')['started_at'] or '') if progress.step_of(build, 'test')['started_at'] else None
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


def hold_out_own(build):
    """Set the blind test aside from the person's rows. Every case is one of their rows; the teacher's are never in it.

    A build started on an approved test keeps that test: its rows are all for training, without those the test asks."""
    fixed = build.test_version  # only a build started on a test has one this early; others get theirs at the approval
    seen = source_rows.examined(build, fixed_tests.kept_apart(build) if fixed else None)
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
        progress.move_on(build, 'test', note=f'{_uses(fixed)} {split["train"]} of your {split["file_rows"]} rows are for training.{left_out}')
        return
    short = '' if split['test'] >= DECISIVE_CASES else f' Fewer than {DECISIVE_CASES} cases cannot show which model is better.'
    progress.move_on(build, 'test', note=f'{split["test"]} of your {split["file_rows"]} rows set aside for the blind test; {split["train"]} for training.{left_out}{short}')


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


class HoldOut(Step):
    """The test of builds from before it was written first: some of the examples, set aside."""
    id = 'hold_out'
    title = 'Hold out a blind test'

    def run(self, build, ctx):
        brief = brief_for(build.spec)
        train, test = teacher.split_planned(build.examples, brief) if brief['test'] else teacher.hold_out(build.examples)
        train = teacher.balanced(train) if build.spec['task'] in ('classification', 'guardrail') else train
        for example in build.examples:
            example['split'] = 'test' if any(example is t for t in test) else 'train' if any(example is t for t in train) else 'dropped'
        build.test_cases = blind_test.numbered([{'input': e['input'], 'expected': e['answer'], 'target': e['target'], 'author': 'teacher'} for e in test])
        short = '' if len(test) >= DECISIVE_CASES else f' Fewer than {DECISIVE_CASES} cases cannot show which model is better.'
        progress.move_on(build, 'hold_out', note=f'{len(test)} examples set aside for the blind test; {len(train)} for training.{short}')


KINDS = {kind.id: kind for kind in (WriteTest(), Approve(), WriteExamples(), HoldOut(), Train(), Evaluate(), Package(), Deploy())}


# ---------------------------------------------------------------------------
# Driving builds
# ---------------------------------------------------------------------------

def resume(build, *, key):
    """Carry a failed build on from the step that failed, with everything the earlier steps made. ``key`` is its new key."""
    build.agent_key = key
    KINDS[build.step].try_again(build)
    build.status, build.error, build.finished_at, build.claimed_until = 'running', '', None, None
    for item in build.steps:
        if item['id'] == build.step or item['state'] == 'failed':  # examples written ahead can fail while the test waits
            item.update(state='pending', note='', started_at=None, finished_at=None)
    build.save()


def stop_work(build):
    """Stop everything a cancelled build started outside itself, whichever step it is on."""
    for kind in KINDS.values():
        kind.cancel(build)


def claimed(build, now):
    """Whether someone is working on a build. A claim further ahead than any can be was made before the clock was set back."""
    return bool(build.claimed_until and now < build.claimed_until <= now + progress.CLAIM)


def claim(build_pk, *, heavy=True):
    """Take a build for one unit of work, or None when it is finished, busy elsewhere, or (heavy=False) on a slow step."""
    now = timezone.now()
    with transaction.atomic():
        build = ModelBuild.all_objects.select_for_update().filter(pk=build_pk).first()
        if build is None or build.status not in ACTIVE or claimed(build, now):
            return None
        step = work_step(build)
        if step is None or (not heavy and KINDS[step].heavy):
            return None
        build.claimed_until = now + progress.CLAIM
        if build.status == 'queued':
            # Said before the first model call returns: listing and loading models can take a while.
            build.status, build.started_at = 'running', build.started_at or now
            progress.step_of(build, build.step).update(state='running', note='Getting the teacher model ready.', started_at=now.isoformat())
            build.save(update_fields=['claimed_until', 'status', 'started_at', 'steps', 'updated_at'])
        else:
            build.save(update_fields=['claimed_until'])
        return build


def stalled(build):
    """Whether a build is waiting for a runner that is not there: nothing claims it and nothing else is being worked on."""
    now = timezone.now()
    if build.status not in ('queued', 'running') or not KINDS[build.step].heavy or build.updated_at > now - STALLED_AFTER:
        return False
    # One runner takes builds in turn, so a build can wait hours behind another one that is moving.
    return not ModelBuild.all_objects.filter(status__in=ACTIVE, claimed_until__gt=now, claimed_until__lte=now + progress.CLAIM).exists()


def paused_since(build):
    """When a build started waiting for a busy computer, or None while it is not waiting for one."""
    return parse_datetime(progress.step_of(build, work_step(build) or build.step).get('paused_at') or '')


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
    return build.awake.get('state') if said_at and now - said_at < progress.CLAIM else None


def advance(build_pk, *, heavy=True):
    """Run one unit of work on a build. Returns the build after it, or None when nothing was done."""
    from modelanvil.agent_access.tools import ToolError
    from modelanvil.runners.external_inference import only_target
    from modelanvil.runners.inference import keep_loaded
    build = claim(build_pk, heavy=heavy)
    if build is None:
        return None
    step = work_step(build)  # not always build.step: training examples are written while the test waits for approval
    kind = KINDS[step]
    paused = False
    build.at_work = step
    build.counted_at = progress.work_clock()
    if 'seconds' in build.work:
        progress.count_elsewhere(build, step)
    try:
        build.started_at = build.started_at or timezone.now()
        if step == build.step:
            build.status = 'running'
        keys.extend_key(build)
        needs.wait_for_drive(build, step)
        # The teacher and the scored models answer many questions in a row, so they stay loaded for the step.
        # Whatever a step asks for, only the connected model the person chose can be reached from here.
        with only_target(teachers.allowed_target(build), sent.recorder(build)), keep_loaded() if kind.heavy else nullcontext():
            kind.run(build, asking.context_for(build))
    except (KeyboardInterrupt, SystemExit):
        # The runner is being stopped. Let go of the build so the next runner need not wait out the claim.
        ModelBuild.all_objects.filter(pk=build.pk).update(claimed_until=None)
        raise
    except Paused as pause:
        paused = True
        progress.pause(build, step, str(pause) or 'This computer is busy with another model. The build carries on by itself when it is free.')
    except Exception as exc:  # noqa: BLE001 - a crashed step fails the build with a readable reason, never leaves it stuck
        # Cancelling revokes the key, so the step in flight usually fails next; that is the cancel, not a failure.
        # It is handled below, also on a full disk: reloading the build would hide the cancel from that check.
        stopped = progress.cancelled(build)
        if not stopped and needs.is_full(exc):
            # Whatever the failure says, there was no room for it. Trying again when there is loses nothing.
            # Back to what was last saved: the step may have marked itself done before the write that failed.
            paused = True
            build.refresh_from_db()
            progress.pause(build, step, f'Waiting for disk space: the disk is full. {needs.FREE_UP} The build then carries on by itself.')
        elif not stopped and needs.files_away():
            paused = True
            build.refresh_from_db()
            progress.pause(build, step, 'Waiting for the drive with your model files. The build then carries on by itself.')
        elif not stopped:
            # A tool failure (an API call that was refused or errored) carries the server's own reason: show it.
            if isinstance(exc, (StepError, ToolError)):
                message = str(exc) if isinstance(exc, StepError) else f'{kind.title} failed: {asking.said(exc)}'
            else:
                log.exception('model build %s failed on %s', build.build_id, step)
                message = f'ModelAnvil hit an internal error on the "{kind.title}" step.'
            progress.mark(build, step, 'failed', message)
            progress.finish(build, 'failed', message)
    if build.status != 'cancelled' and progress.cancelled(build):
        progress.mark(build, step, 'skipped', 'Cancelled.')
        progress.finish(build, 'cancelled')
        stop_work(build)  # the cancel may have come while this step was queueing the training
    progress.count_work(build, step)
    elsewhere = build.status == 'running' and not paused and KINDS[build.step].works_elsewhere(build)
    if 'seconds' in build.work:
        build.work = {**build.work, 'at': timezone.now().isoformat() if elsewhere else None}
    build.claimed_until = None
    progress.store(build)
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
