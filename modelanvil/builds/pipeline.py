"""Carry a model build through its steps without clicks: write, hold out, approve, train, evaluate, package, deploy.

Each step is an ordinary public API call made in-process on behalf of the person who started the build (the same
dispatcher the agent tools use), so roles, project limits, budgets, preflight and audit all apply unchanged. The
build holds its own short-lived API key for that, created when the build starts and switched off when it ends.

``advance(build)`` does one unit of work and returns. A runner (``manage.py run_model_builds``) calls it in a loop;
reading a build also advances the cheap polling steps, so a build moves while someone is watching even without one.
"""
from __future__ import annotations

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
from modelanvil.builds import own_data, teacher
from modelanvil.core.decision_report import BETTER, DECISIVE_CASES, NO_CLEAR_DIFFERENCE, TOO_FEW_CASES, WORSE, explain, judge, judge_counts, wilson_interval
from modelanvil.core.tenancy import get_active_project, get_active_tenant, set_active_project, set_active_tenant

log = logging.getLogger(__name__)
CLAIM = timedelta(minutes=10)
KEY_LIFETIME = timedelta(days=3)
HEAVY = ('write', 'evaluate')
# A connected provider that times out or rate-limits is asked again after these waits before the build gives up.
RETRY_SECONDS = (2, 15, 60)
# An unclaimed build that a runner has not touched for this long has no runner.
STALLED_AFTER = timedelta(seconds=60)
# Refusals that say the GPU can't hold or run the model, so the CPU is worth trying. Anything else would fail there too.
GPU_REFUSED = re.compile(r'could not load or generate|memory|non-finite|\bGPU\b|\bMPS\b|\bCUDA\b|\bdevice\b', re.I)
ON_CPU = ' The GPU could not run it, so it runs on the CPU, which is slower.'
SEEDS_PER_EXAMPLE = 8  # more sampled calls than one example can make, so a resumed run never repeats a seed
TITLES = {'write': 'Write examples', 'hold_out': 'Hold out a blind test', 'approve': 'Approve test cases', 'train': 'Train',
          'evaluate': 'Score against the base model', 'package': 'Package', 'deploy': 'Deploy'}

OWN_TITLES = {'hold_out': 'Set aside a blind test from your examples', 'write': 'Fill labels that are short'}

OUTCOME_WORDS = {BETTER: 'Better than the base model', WORSE: 'Worse than the base model',
                 NO_CLEAR_DIFFERENCE: 'No clear difference', TOO_FEW_CASES: 'Too few cases to tell'}

HELD_BACK = {
    WORSE: 'Not deployed: the trained model scored worse than the base model on the blind test.',
    NO_CLEAR_DIFFERENCE: 'Not deployed: the blind test found no clear difference from the base model.',
    TOO_FEW_CASES: f'Not deployed: the blind test had fewer than {DECISIVE_CASES} cases, too few to show whether training helped.',
}


class StepError(Exception):
    pass


class Paused(Exception):
    """The computer is busy with someone else's chat or training. The build waits and carries on by itself."""


def is_busy(exc):
    """Whether a refused call only means the device or the model slot is taken right now (device_admission, inference)."""
    return 'is busy' in f'{exc.message} {exc.details or ""}'


def initial_steps(task, *, own=False):
    """A build's steps in order. With the person's own rows the blind test is set aside first, and only then are gaps filled."""
    from modelanvil.runners.model_spec import is_preview
    titles = {**TITLES, 'evaluate': 'Answer the blind test side by side'} if is_preview(task) else dict(TITLES)
    order = STEPS
    if own:
        titles.update(OWN_TITLES)
        order = ('hold_out', 'write', *STEPS[2:])
    return [{'id': step, 'title': titles[step], 'state': 'pending', 'note': '', 'started_at': None, 'finished_at': None} for step in order]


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
    return ApiKey.objects.create(tenant_id=build.tenant_id, project_id=build.project_id, name=f'Model build {build.name}'[:200],
                                 secret_hash=hashed, role=granted, created_by=user, expires_at=timezone.now() + KEY_LIFETIME)


def extend_key(build):
    """Keep the key alive while the build is still moving, e.g. after days waiting for test-case approval."""
    from modelanvil.identity.models import ApiKey
    if build.agent_key_id:
        ApiKey.objects.filter(pk=build.agent_key_id, is_active=True).update(expires_at=timezone.now() + KEY_LIFETIME)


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
        waits, again = iter(RETRY_SECONDS), True
        while True:
            beat()
            started = time.monotonic()
            try:
                answer = _chat(ctx, model, messages, max_tokens, temperature, seed=sample_seed, device=place['device'])
                if timings is not None:
                    timings.append(time.monotonic() - started)
                return answer
            except ToolError as exc:
                if is_busy(exc):
                    raise Paused from None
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

def _renew(build):
    """Hold the claim while a long step makes progress, so another runner never starts the same step twice."""
    build.claimed_until = timezone.now() + CLAIM
    ModelBuild.all_objects.filter(pk=build.pk).update(claimed_until=build.claimed_until)


def _step(build, step_id):
    return next(item for item in build.steps if item['id'] == step_id)


def _mark(build, step_id, state, note=None):
    item = _step(build, step_id)
    now = timezone.now().isoformat()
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


def _next(build, step_id, state='done', note=None):
    _mark(build, step_id, state, note)
    order = [item['id'] for item in build.steps]
    index = order.index(step_id)
    if index + 1 < len(order):
        build.step = order[index + 1]
    else:
        _finish(build, 'completed')


def _finish(build, status, error=''):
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


def rank_teacher(model):
    """Connected providers first (usually far larger than anything local), then the largest local model.

    Among providers the first listed wins: their names rarely say a size, and a small one that does isn't better for it.
    """
    external = model.get('owned_by') == 'external-provider'
    return (external, 0 if external else size_in_name(model.get('name') or str(model.get('id'))))


def planned_teacher(tenant, project, chosen=''):
    """The teacher a plan names: ``{'id', 'name', 'outside'}``. Outside means the text leaves this computer.

    A local teacher that nobody chose has no id: the largest one is picked when writing starts."""
    from modelanvil.runners.external_inference import catalog
    connected = catalog(tenant, project)
    found = next((m for m in connected if not chosen or m['id'] == chosen), None)
    if found:
        return {'id': found['id'], 'name': found['name'], 'outside': True}
    return {'id': chosen, 'name': '', 'outside': False}


def pick_teacher(ctx, build):
    """``(model id, note)``. The teacher writes and reviews every example, so the strongest available model is used."""
    if build.teacher_model:
        return build.teacher_model, ''
    from modelanvil.agent_access.tools import rows
    models = [m for m in rows(ctx.ok('GET', '/inference/models/', 'Listing chat models'))
              if not m.get('training_run_id') and not m.get('deployment')]
    if (build.plan.get('teacher') or {}).get('outside') is False:
        # The plan said nothing leaves this computer, so a provider connected since then is not used.
        models = [m for m in models if m.get('owned_by') != 'external-provider']
    if not models:
        if build.source:
            short = ', '.join(f'{label}: {n} more' for label, n in ((build.result.get('split') or {}).get('fill') or {}).items() if label != 'help')
            raise StepError(f'Your examples have too few rows to train on{f" ({short})" if short else ""}, and no chat model is available to write the '
                            'missing ones. Add rows and start again, or download a model in Models and carry on.')
        raise StepError('No chat model is available to write examples. Download a model in Models first.')
    choice = max(models, key=rank_teacher)
    trained = (build.plan.get('base_model') or {}).get('name') or ''
    note = ''
    if trained and trained.lower() in str(choice.get('name') or '').lower():
        note = (f'The only teacher available is {choice.get("name")}, the same model being trained, so examples and reviews '
                'may be weaker. Connect a larger chat model for better results.')
    return str(choice['id']), note


def step_write(build, ctx):
    wanted = (build.result.get('split') or {}).get('fill') or {} if build.source else {}
    if build.source and not wanted:
        _next(build, 'write', 'skipped', 'Not needed: your own examples are enough to train on, so no teacher model was used.')
        return
    # The person's rows stay here: a written message too close to one is thrown away, and the teacher never sees the row.
    private = [row['input'] for row in own_rows(build)['rows']] if build.source else ()
    model, warning = pick_teacher(ctx, build)
    build.teacher_model = model
    if warning:
        build.result = {**build.result, 'teacher_warning': warning}
        build.save(update_fields=['result', 'updated_at'])
    warning = build.result.get('teacher_warning', '')
    if not build.result.get('dimensions'):
        _mark(build, 'write', 'running', 'The teacher model is planning how requests vary.')
    build.save(update_fields=['teacher_model', 'steps', 'updated_at'])

    def progress(done, examples, dimensions):
        verified = sum(e['status'] == 'verified' for e in examples)
        planned = brief['count']
        extra = ' Writing more for the labels that are short.' if done > planned else ''
        _mark(build, 'write', 'running', f'{done} of {max(done, planned)} written, {verified} kept.{extra}{ON_CPU if place.get("moved") else ""}')
        build.examples = examples
        build.result = {**build.result, 'dimensions': dimensions}
        build.save(update_fields=['examples', 'result', 'steps', 'updated_at'])

    def cancelled():
        return ModelBuild.all_objects.filter(pk=build.pk, status='cancelled').exists()

    brief = fill_brief(build.spec, wanted) if build.source else brief_for(build.spec)
    place = {'device': gpu_for(ctx, model)}
    try:
        # Every finished example is saved, so a build that was paused or restarted carries on after the last one.
        chat = chat_with(ctx, model, seed=build_seed(build) + SEEDS_PER_EXAMPLE * len(build.examples),
                         place=place, beat=lambda: _renew(build))
        written = teacher.write_examples(brief, chat, progress=progress, cancelled=cancelled,
                                         dimensions=build.result.get('dimensions'), done=build.examples, private=private)
    except teacher.TeacherError as exc:
        raise StepError(str(exc)) from None
    build.examples = written['examples']
    if build.source:
        finish_filling(build, wanted, warning)
        return
    kept = [e for e in build.examples if e['status'] == 'verified']
    if len(kept) < 8:
        raise StepError(f'Only {len(kept)} examples passed review; at least 8 are needed. Try a stronger teacher model or a clearer description.')
    short = teacher.short_labels(brief, build.examples)
    if short:
        # Training on a lopsided set teaches one answer to everything, so stop before spending time on it.
        counts = ', '.join(f'{label}: {count}' for label, count in short.items())
        least = teacher.least_per_label(brief)
        raise StepError(f'Too few examples passed review for some labels ({counts}; at least {least} each are needed). A model trained on '
                        f'these would give the same answer to everything. Connect a stronger teacher model, or describe how the labels differ. {warning}'.strip())
    note = f'{len(kept)} of {len(build.examples)} examples passed both reviewers.'
    _next(build, 'write', note=f'{note} {warning}'.strip())


def finish_filling(build, wanted, warning):
    """Close the writing step of a build from the person's own rows, or stop it when a label still has almost nothing to learn from."""
    kept = {target: sum(e['status'] == 'verified' and e['target'] == target for e in build.examples) for target in wanted}
    bare = {target: own_data.TRAIN_MINIMUM - n + kept[target] for target, n in wanted.items()}
    bare = {target: n for target, n in bare.items() if n < (own_data.TRAIN_MINIMUM if target == 'help' else 2)}
    if bare:
        counts = ', '.join(f'{target}: {n}' for target, n in bare.items() if target != 'help')
        raise StepError(f'Too few rows to train on{f" for some labels ({counts})" if counts else ""}, even with what the teacher model wrote. '
                        f'Add your own rows, or use a stronger teacher model. {warning}'.strip())
    for example in build.examples:
        example['split'] = 'train' if example['status'] == 'verified' else 'dropped'
    build.result = {**build.result, 'split': {**build.result['split'], 'teacher': sum(kept.values())}}
    _next(build, 'write', note=f'The teacher model wrote {sum(kept.values())} training rows for what was short. None are in the blind test. {warning}'.strip())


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


def own_rows(build):
    """The rows of the exact dataset version this build was started from, examined for its spec."""
    from modelanvil.api.resource_inspection import prepared_manifest
    from modelanvil.runners.training.managed import guided_tokenizer
    revision = build.source_revision
    if revision is None or revision.manifest_digest != build.source.get('manifest_digest'):
        raise StepError('The dataset version this build was started from is no longer available.')
    try:
        with acting_for(build):
            prepared = prepared_manifest(revision)
    except (ValueError, OSError) as exc:
        raise StepError(f'The examples could not be read. {exc if isinstance(exc, ValueError) else ""}'.strip()) from None
    return own_data.examine(prepared, build.spec, guided_tokenizer())


def hold_out_own(build):
    """Set the blind test aside from the person's rows. Every case is one of their rows; the teacher's are never in it."""
    seen = own_rows(build)
    stop = next((item for item in own_data.checks(seen, build.spec) if item['severity'] == 'blocking'), None)
    if stop:
        raise StepError(stop['message'])
    sorting = build.spec['task'] in own_data.SORTING
    build.test_cases = [{'input': row['input'], 'expected': row['answer'], 'target': row['answer'] if sorting else 'help', 'author': 'person',
                         'row': row['row']} for row in seen['test']]
    split = {**seen['split'], 'teacher': 0, 'fill': seen['fill']}
    build.result = {**build.result, 'split': split, 'split_rows': {side: [row['id'] for row in seen[side]] for side in ('train', 'test')}}
    dropped = sum(split['dropped'].values())
    left_out = f' {dropped} left out.' if dropped else ''
    short = '' if split['test'] >= DECISIVE_CASES else f' Fewer than {DECISIVE_CASES} cases cannot show which model is better.'
    _next(build, 'hold_out', note=f'{split["test"]} of your {split["file_rows"]} rows set aside for the blind test; {split["train"]} for training.{left_out}{short}')


def training_file(build):
    """The training rows of a build as JSONL: the teacher's examples, and the person's own rows when it has them."""
    written = [e for e in build.examples if e.get('split') == 'train']
    if not build.source:
        return teacher.training_jsonl(written)
    chosen = set(build.result['split_rows']['train'])
    return own_data.training_records([row for row in own_rows(build)['rows'] if row['id'] in chosen], written)


def link_source(build):
    """Record that the training dataset was made from the person's dataset version, so passports and lineage can say so."""
    from modelanvil.artifacts.models import DatasetRevision, LineageEdge
    made = DatasetRevision.all_objects.filter(pk=build.dataset_revision, tenant_id=build.tenant_id).first()
    if made and made.manifest_artifact_id and build.source_revision and build.source_revision.manifest_artifact_id:
        LineageEdge.all_objects.get_or_create(tenant_id=build.tenant_id, parent_artifact=build.source_revision.manifest_artifact,
                                              child_artifact=made.manifest_artifact, relation='build_training_rows',
                                              defaults={'detail': {'build_id': str(build.build_id)}})


def writing_pace(project_id):
    """Seconds per example in this project's latest build that wrote its examples, or None. Waiting counts too, as it will next time."""
    for build in ModelBuild.objects.filter(project_id=project_id).order_by('-created_at')[:10]:
        step = next((s for s in build.steps if s['id'] == 'write' and s['state'] == 'done'), None)
        started, finished = (parse_datetime(step[key] or '') for key in ('started_at', 'finished_at')) if step else (None, None)
        if started and finished and build.examples:
            return max(0.1, (finished - started).total_seconds() / len(build.examples))
    return None


def step_hold_out(build, ctx):
    if build.source:
        hold_out_own(build)
        return
    brief = brief_for(build.spec)
    train, test = teacher.split_planned(build.examples, brief) if brief['test'] else teacher.hold_out(build.examples)
    train = teacher.balanced(train) if build.spec['task'] in ('classification', 'guardrail') else train
    for example in build.examples:
        example['split'] = 'test' if any(example is t for t in test) else 'train' if any(example is t for t in train) else 'dropped'
    build.test_cases = [{'input': e['input'], 'expected': e['answer'], 'target': e['target'], 'author': 'teacher'} for e in test]
    short = '' if len(test) >= DECISIVE_CASES else f' Fewer than {DECISIVE_CASES} cases cannot show which model is better.'
    _next(build, 'hold_out', note=f'{len(test)} examples set aside for the blind test; {len(train)} for training.{short}')


def step_approve(build, ctx):
    if build.review == 'skip':
        _next(build, 'approve', 'skipped', 'Review was skipped when the build started.')
    elif build.approved_at:
        _next(build, 'approve', note='Approved.')
    else:
        _mark(build, 'approve', 'waiting', f'Check the {min(10, len(build.test_cases))} test cases, then approve.')
        build.status = 'waiting'


def dataset_name(build, kind='teacher examples'):
    """A free name for the build's dataset. Dataset names are unique in a workspace, but two builds may share a name, so
    the name ends with part of the build's id. A build that uploads again after a failure gets a number as well."""
    from modelanvil.artifacts.models import Dataset
    title = f'{build.name} ({kind} {str(build.build_id)[-6:]}'
    taken = set(Dataset.all_objects.filter(tenant_id=build.tenant_id, name__startswith=title).values_list('name', flat=True))
    names = (f'{title}{number})' for number in itertools.chain([''], (f', {n}' for n in itertools.count(2))))
    return next(name for name in names if name not in taken)


def step_train(build, ctx):
    from modelanvil.agent_access import tools
    from modelanvil.agent_access.tools import ToolError
    try:
        if not build.dataset_revision:
            title = dataset_name(build, 'training rows' if build.source else 'teacher examples')
            uploaded = tools.upload_dataset(ctx, {'name': title, 'content': training_file(build), 'validation_percent': 10, 'test_percent': 0})
            build.dataset_revision = uploaded['revision']['id']
            if build.source:
                link_source(build)
            _mark(build, 'train', 'running', f'Dataset ready with {uploaded["revision"].get("row_count")} examples.')
            return
        if not build.training_run:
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
    if status == 'completed':
        trained, base = trained_models(build)
        build.result = {**build.result, 'trained_model': trained, 'base_model': base,
                        'training_loss': run.get('latest_loss'), 'training_steps': run.get('total_steps')}
        _next(build, 'train', note=f'Finished {run.get("total_steps")} steps.')
    elif status in ('failed', 'cancelled'):
        raise StepError(f'The training run {status}. Open it on Fine-tune for the reason.')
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
    """The shared outcome (core/decision_report.py) for a build's scored blind test, with both models' scores."""
    base, trained = [bool(c['base_passed']) for c in cases], [bool(c['trained_passed']) for c in cases]
    total = len(cases)
    return {**judge(trained, base), 'base_passed': sum(base), 'trained_passed': sum(trained),
            'base_score': round(sum(base) / total, 3) if total else None, 'trained_score': round(sum(trained) / total, 3) if total else None}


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
    return {**summary, 'reason': explain(summary), 'base_range': wilson_interval(summary['base_passed'], total) if total else None,
            'trained_range': wilson_interval(summary['trained_passed'], total) if total else None, **test_authors(cases)}


def test_authors(cases):
    """Who wrote the blind cases. Builds saved before this was recorded say unknown instead of guessing."""
    counts = {author: sum(c.get('author') == author for c in cases) for author in ('teacher', 'person')}
    if not cases or sum(counts.values()) != len(cases):
        return {'test_author': 'unknown', 'test_authors': None}
    return {'test_author': 'both' if all(counts.values()) else 'teacher' if counts['teacher'] else 'person', 'test_authors': counts}


def evaluation_note(summary):
    return (f'{OUTCOME_WORDS[summary["outcome"]]}: {summary["trained_passed"]} of {summary["cases"]} passed, base model {summary["base_passed"]} '
            '(the base model was given the instructions; yours got the bare message).')


def answer_tokens(cases):
    """Room for the longest expected answer (about 3 characters a token, doubled), so JSON and chat replies are not cut off."""
    longest = max((len(str(case.get('expected') or '')) for case in cases), default=0)
    return min(256, max(64, 2 * math.ceil(longest / 3)))  # 256 is the most a chat call accepts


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
    cases = [{**case, 'base_answer': base, 'trained_answer': trained}
             for case, base, trained in zip(build.test_cases, answers['base'], answers['trained'], strict=True)]
    build.result = {**build.result, 'cases': cases, 'preview': {'cases': len(cases), 'reason': PREVIEW_REASON[build.spec['task']]}}
    _next(build, 'evaluate', note=f'Both models answered {len(cases)} test cases. Compare the answers; a preview gets no score.')


def step_evaluate(build, ctx):
    from modelanvil.runners.model_spec import is_preview
    from modelanvil.runners.task_metrics import score
    trained, base = build.result.get('trained_model'), build.result.get('base_model')
    if not trained or not base:
        raise StepError('The trained or base model is missing, so the blind test cannot run.')
    config, cases = scorer_config(build.spec), []
    limit = answer_tokens(build.test_cases)
    instructions = base_instructions(build.spec)
    answers = {'base': [], 'trained': [], **(build.result.get('answers') or {})}
    # Both models answer on the same device, also when a restart comes between their answers.
    moved = bool(build.result.get('answers_on_cpu'))
    place = {'device': None if moved else gpu_for(ctx, base, trained), 'moved': moved}
    timings = list(build.result.get('answer_seconds') or [])
    prompts = [[{'role': 'user', 'content': case['input']}] for case in build.test_cases]
    system = {'role': 'system', 'content': instructions}
    # One model at a time, all its answers in a row: each model is loaded once instead of once per question.
    sides = [(side, title, messages, chat_with(ctx, model, place=place, beat=lambda: _renew(build),
                                                 timings=timings if side == 'trained' else None))
             for side, model, title, messages in (('base', base, 'Base model', [[system, *prompt] for prompt in prompts]),
                                                  ('trained', trained, 'Your model', prompts))]
    while unfinished := next((side for side in sides if len(answers[side[0]]) < len(prompts)), None):
        side, title, messages, ask = unfinished
        reply = ask(messages[len(answers[side])], limit, 0.0)
        if place['moved'] and not moved:
            # Answers from the GPU can't be compared with answers from the CPU, so both models start over there.
            moved, answers = True, {'base': [], 'trained': []}
            timings.clear()
        else:
            answers[side].append(reply)
        _mark(build, 'evaluate', 'running', f'{title}: {len(answers[side])} of {len(prompts)} test cases answered.{ON_CPU if moved else ""}')
        build.result = {**build.result, 'answers': answers, 'answers_on_cpu': moved, 'answer_seconds': timings}
        build.save(update_fields=['result', 'steps', 'updated_at'])
    for key in ('answers', 'answers_on_cpu', 'answer_seconds'):
        build.result.pop(key, None)
    if build.spec.get('latency_ms') and timings:
        build.result = {**build.result, 'speed': measured_speed(build, timings, place['device'])}
    if is_preview(build.spec['task']):
        finish_preview(build, answers)
        return
    for case, base_answer, trained_answer in zip(build.test_cases, answers['base'], answers['trained'], strict=True):
        base_score, base_passed = score(base_answer, case['expected'], build.spec['metric'], config)
        trained_score, trained_passed = score(trained_answer, case['expected'], build.spec['metric'], config)
        cases.append({**case, 'base_answer': base_answer, 'trained_answer': trained_answer, 'base_passed': bool(base_passed),
                      'trained_passed': bool(trained_passed), 'base_score': base_score, 'trained_score': trained_score})
    summary = {**verdict(cases), 'base_instructions': instructions}
    build.result = {**build.result, 'evaluation': summary, 'cases': cases}
    _next(build, 'evaluate', note=evaluation_note(summary))


def step_package(build, ctx):
    _next(build, 'package', 'skipped', 'Served from this computer as trained. Export a 4-bit file from Models when you need one for another device.')


def step_deploy(build, ctx):
    from modelanvil.agent_access import tools
    from modelanvil.agent_access.tools import ToolError
    from modelanvil.runners.model_spec import is_preview
    if is_preview(build.spec['task']):
        _next(build, 'deploy', 'skipped', 'Not deployed: this job is a preview, so the build never deploys it. Compare the answers, then deploy it from Models if you like them.')
        return
    outcome = (evaluation_of(build) or {}).get('outcome')
    if build.deploy_policy == 'never':
        _next(build, 'deploy', 'skipped', 'Deploying was turned off for this build.')
        return
    if outcome != BETTER:
        _next(build, 'deploy', 'skipped', HELD_BACK.get(outcome, HELD_BACK[NO_CLEAR_DIFFERENCE]))
        return
    try:
        tools.deploy_model(ctx, {'name': build.name, 'model_version': build.result['trained_model']})
    except ToolError as exc:
        raise StepError(exc.message) from None
    build.result = {**build.result, 'deployment': build.name}
    _next(build, 'deploy', note=f'Serving as "{build.name}". The previous version stays one click away.')


def build_of(run):
    """The build that started this training run, looked up inside the run's own workspace, or None."""
    return ModelBuild.all_objects.filter(tenant_id=run.tenant_id, training_run=str(run.run_id)).order_by('-created_at').first()


def unproven_outcome(version):
    """The blind-test outcome of the build that made this model when it was not shown to be better, or ''.

    Deploying such a model is a person's choice, and the deployment history says so."""
    from modelanvil.runners.models import TrainingRun
    run = TrainingRun.all_objects.filter(tenant_id=version.tenant_id, output_model_version=version).order_by('-created_at').first()
    build = build_of(run) if run else None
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
    item, _ = deployments.deploy(tenant=build.tenant_id, project=build.project, name=build.name, version=version, actor=actor,
                                 unproven=outcome if outcome != BETTER else '')
    build.result = {**build.result, 'deployment': build.name, 'used_anyway': outcome}
    _mark(build, 'deploy', 'done', f'Serving as "{build.name}" because a person chose to. Blind test: {OUTCOME_WORDS[outcome].lower()}.')
    build.save(update_fields=['result', 'steps', 'updated_at'])
    return item


RUN = {'write': step_write, 'hold_out': step_hold_out, 'approve': step_approve, 'train': step_train,
       'evaluate': step_evaluate, 'package': step_package, 'deploy': step_deploy}


# ---------------------------------------------------------------------------
# Driving builds
# ---------------------------------------------------------------------------

def resume(build, *, user=None, role=None):
    """Carry a failed build on from the step that failed, with everything the earlier steps made."""
    build.agent_key = issue_key(build, user=user, role=role)
    if build.step == 'train':
        build.training_run = ''  # the failed run stays on Fine-tune; the dataset is used again
    build.status, build.error, build.finished_at, build.claimed_until = 'running', '', None, None
    _step(build, build.step).update(state='pending', note='', started_at=None, finished_at=None)
    build.save()


def claim(build_pk, *, heavy=True):
    """Take a build for one unit of work, or None when it is finished, busy elsewhere, or (heavy=False) on a slow step."""
    now = timezone.now()
    with transaction.atomic():
        build = ModelBuild.all_objects.select_for_update().filter(pk=build_pk).first()
        if build is None or build.status not in ACTIVE or (build.claimed_until and build.claimed_until > now):
            return None
        if not heavy and build.step in HEAVY:
            return None
        build.claimed_until = now + CLAIM
        build.save(update_fields=['claimed_until'])
        return build


def stalled(build):
    """Whether a build is waiting for a runner that is not there: nothing claims it and nothing else is being worked on."""
    now = timezone.now()
    if build.status not in ('queued', 'running') or build.step not in HEAVY or build.updated_at > now - STALLED_AFTER:
        return False
    # One runner takes builds in turn, so a build can wait hours behind another one that is moving.
    return not ModelBuild.all_objects.filter(status__in=ACTIVE, claimed_until__gt=now).exists()


def advance(build_pk, *, heavy=True):
    """Run one unit of work on a build. Returns the build after it, or None when nothing was done."""
    from modelanvil.agent_access.tools import ToolError
    from modelanvil.runners.inference import keep_loaded
    build = claim(build_pk, heavy=heavy)
    if build is None:
        return None
    if build.status == 'waiting' and build.step == 'approve' and not build.approved_at:
        ModelBuild.all_objects.filter(pk=build.pk).update(claimed_until=None)
        return None
    def cancelled():
        return ModelBuild.all_objects.filter(pk=build.pk, status='cancelled').exists()

    paused = False
    try:
        build.started_at = build.started_at or timezone.now()
        build.status = 'running'
        extend_key(build)
        # The teacher and the scored models answer many questions in a row, so they stay loaded for the step.
        with keep_loaded() if build.step in HEAVY else nullcontext():
            RUN[build.step](build, context_for(build))
    except (KeyboardInterrupt, SystemExit):
        # The runner is being stopped. Let go of the build so the next runner need not wait out the claim.
        ModelBuild.all_objects.filter(pk=build.pk).update(claimed_until=None)
        raise
    except Paused:
        paused = True
        _mark(build, build.step, 'running', 'This computer is busy with another model. The build carries on by itself when it is free.')
    except (StepError, ToolError) as exc:
        # Cancelling revokes the key, so the step in flight usually fails next; that is the cancel, not a failure.
        # A tool failure (an API call that was refused or errored) carries the server's own reason: show it.
        message = str(exc) if isinstance(exc, StepError) else f'{TITLES[build.step]} failed: {exc.message}'
        if not cancelled():
            _mark(build, build.step, 'failed', message)
            _finish(build, 'failed', message)
    except Exception:  # noqa: BLE001 - a crashed step fails the build with a readable reason, never leaves it stuck
        if not cancelled():
            log.exception('model build %s failed on %s', build.build_id, build.step)
            message = f'ModelAnvil hit an internal error on the "{TITLES[build.step]}" step.'
            _mark(build, build.step, 'failed', message)
            _finish(build, 'failed', message)
    if build.status != 'cancelled' and cancelled():
        _mark(build, build.step, 'skipped', 'Cancelled.')
        _finish(build, 'cancelled')
        stop_training(build)  # the cancel may have come while this step was queueing the training
    build.claimed_until = None
    build.save()
    # A paused build did nothing, so the runner waits its usual interval instead of coming straight back.
    return None if paused else build


def run_due(*, limit=20, heavy=True):
    """Advance every active build once. Returns how many did work."""
    done = 0
    for pk in ModelBuild.all_objects.filter(status__in=ACTIVE).order_by('created_at').values_list('pk', flat=True)[:limit]:
        if advance(pk, heavy=heavy) is not None:
            done += 1
    return done
