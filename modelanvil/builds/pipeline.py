"""Carry a model build through its steps without clicks: write, hold out, approve, train, evaluate, package, deploy.

Each step is an ordinary public API call made in-process on behalf of the person who started the build (the same
dispatcher the agent tools use), so roles, project limits, budgets, preflight and audit all apply unchanged. The
build holds its own short-lived API key for that, created when the build starts and switched off when it ends.

``advance(build)`` does one unit of work and returns. A runner (``manage.py run_model_builds``) calls it in a loop;
reading a build also advances the cheap polling steps, so a build moves while someone is watching even without one.
"""
from __future__ import annotations

import logging
import math
from datetime import timedelta

from django.db import transaction
from django.utils import timezone

from modelanvil.builds.models import ACTIVE, STEPS, ModelBuild
from modelanvil.builds import teacher

log = logging.getLogger(__name__)
CLAIM = timedelta(minutes=10)
KEY_LIFETIME = timedelta(days=3)
HEAVY = ('write', 'evaluate')
TITLES = {'write': 'Write examples', 'hold_out': 'Hold out a blind test', 'approve': 'Approve test cases', 'train': 'Train',
          'evaluate': 'Score against the base model', 'package': 'Package', 'deploy': 'Deploy'}


class StepError(Exception):
    pass


def initial_steps():
    return [{'id': step, 'title': TITLES[step], 'state': 'pending', 'note': '', 'started_at': None, 'finished_at': None} for step in STEPS]


def brief_for(spec):
    from modelanvil.runners.model_spec import teacher_brief
    base = teacher_brief(spec)
    label = spec['task'] in ('classification', 'guardrail')
    return {'mode': 'label' if label else 'assistant', 'task': spec['description'], 'rules': base['rules'],
            'labels': list(spec['labels']) if label else [], 'language': spec['language'], 'count': spec['examples'],
            'decline_share': 0.25 if spec['task'] == 'chat' else 0.0}


def scorer_config(spec):
    if spec['metric'] == 'label':
        return {'labels': list(spec['labels'])}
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


def chat_with(ctx, model):
    from modelanvil.agent_access.tools import _chat

    def chat(messages, max_tokens, temperature):
        return _chat(ctx, model, messages, max_tokens, temperature).get('reply') or ''
    return chat


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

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
        # Renew the claim as a long step makes progress, so another runner never starts the same step twice.
        build.claimed_until = timezone.now() + CLAIM
        ModelBuild.all_objects.filter(pk=build.pk).update(claimed_until=build.claimed_until)


def _next(build, step_id, state='done', note=None):
    _mark(build, step_id, state, note)
    index = STEPS.index(step_id)
    if index + 1 < len(STEPS):
        build.step = STEPS[index + 1]
    else:
        _finish(build, 'completed')


def _finish(build, status, error=''):
    build.status = status
    build.error = error[:2000]
    build.finished_at = timezone.now()
    build.claimed_until = None
    revoke_key(build)


def pick_teacher(ctx, build):
    if build.teacher_model:
        return build.teacher_model
    from modelanvil.agent_access.tools import rows
    models = rows(ctx.ok('GET', '/inference/models/', 'Listing chat models'))
    choice = next((m for m in models if not m.get('training_run_id')), None) or (models[0] if models else None)
    if not choice:
        raise StepError('No chat model is available to write examples. Download a model in Models first.')
    return str(choice['id'])


def step_write(build, ctx):
    model = pick_teacher(ctx, build)
    build.teacher_model = model
    _mark(build, 'write', 'running', 'The teacher model is planning how requests vary.')
    build.save(update_fields=['teacher_model', 'steps', 'updated_at'])

    def progress(done, examples):
        verified = sum(e['status'] == 'verified' for e in examples)
        _mark(build, 'write', 'running', f'{done} of {build.spec["examples"]} written, {verified} kept.')
        build.examples = examples
        build.save(update_fields=['examples', 'steps', 'updated_at'])

    def cancelled():
        return ModelBuild.all_objects.filter(pk=build.pk, status='cancelled').exists()

    try:
        written = teacher.write_examples(brief_for(build.spec), chat_with(ctx, model), progress=progress, cancelled=cancelled)
    except teacher.TeacherError as exc:
        raise StepError(str(exc)) from None
    build.examples = written['examples']
    kept = [e for e in build.examples if e['status'] == 'verified']
    if len(kept) < 8:
        raise StepError(f'Only {len(kept)} examples passed review; at least 8 are needed. Try a stronger teacher model or a clearer description.')
    _next(build, 'write', note=f'{len(kept)} of {len(build.examples)} examples passed both reviewers.')


def step_hold_out(build, ctx):
    train, test = teacher.hold_out(build.examples)
    for example in build.examples:
        example['split'] = 'test' if any(example is t for t in test) else 'train' if any(example is t for t in train) else 'dropped'
    build.test_cases = [{'input': e['input'], 'expected': e['answer'], 'target': e['target']} for e in test]
    _next(build, 'hold_out', note=f'{len(test)} examples set aside for the blind test; {len(train)} for training.')


def step_approve(build, ctx):
    if build.review == 'skip':
        _next(build, 'approve', 'skipped', 'Review was skipped when the build started.')
    elif build.approved_at:
        _next(build, 'approve', note='Approved.')
    else:
        _mark(build, 'approve', 'waiting', f'Check the {min(10, len(build.test_cases))} test cases, then approve.')
        build.status = 'waiting'


def step_train(build, ctx):
    from modelanvil.agent_access import tools
    from modelanvil.agent_access.tools import ToolError
    try:
        if not build.dataset_revision:
            train = [e for e in build.examples if e.get('split') == 'train']
            uploaded = tools.upload_dataset(ctx, {'name': f'{build.name} (teacher examples)'[:200], 'content': teacher.training_jsonl(train),
                                                  'validation_percent': 10, 'test_percent': 0})
            build.dataset_revision = uploaded['revision']['id']
            _mark(build, 'train', 'running', f'Dataset ready with {uploaded["revision"].get("row_count")} examples.')
            return
        if not build.training_run:
            started = tools.start_fine_tune(ctx, {'dataset_revision': build.dataset_revision})
            build.training_run = str(started['run']['run_id'])
            _mark(build, 'train', 'running', f'Training queued: {started["steps"]} steps.')
            return
        run = tools.get_training_run(ctx, {'run_id': build.training_run})
    except ToolError as exc:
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


def trained_models(build):
    """(trained, base) model version ids of the build's finished training run."""
    from modelanvil.runners.models import TrainingRun
    record = (TrainingRun.all_objects.select_related('output_model_version', 'base_model_version')
              .filter(tenant_id=build.tenant_id, run_id=build.training_run).first())
    if record is None or record.output_model_version is None or record.base_model_version is None:
        raise StepError('Training finished without a model to score.')
    return str(record.output_model_version.model_version_id), str(record.base_model_version.model_version_id)


def verdict(cases):
    total = len(cases)
    base = sum(c['base_passed'] for c in cases)
    trained = sum(c['trained_passed'] for c in cases)
    wins = sum(c['trained_passed'] and not c['base_passed'] for c in cases)
    losses = sum(c['base_passed'] and not c['trained_passed'] for c in cases)
    margin = max(2, math.ceil(total * 0.1))
    outcome = 'better' if trained - base >= margin and wins > losses else 'worse' if base - trained >= margin and losses > wins else 'unclear'
    return {'outcome': outcome, 'cases': total, 'base_passed': base, 'trained_passed': trained, 'wins': wins, 'losses': losses,
            'base_score': round(base / total, 3) if total else None, 'trained_score': round(trained / total, 3) if total else None}


def answer_tokens(cases):
    """Room for the longest expected answer (about 3 characters a token, doubled), so JSON and chat replies are not cut off."""
    longest = max((len(str(case.get('expected') or '')) for case in cases), default=0)
    return min(512, max(64, 2 * math.ceil(longest / 3)))


def step_evaluate(build, ctx):
    from modelanvil.runners.task_metrics import score
    trained, base = build.result.get('trained_model'), build.result.get('base_model')
    if not trained or not base:
        raise StepError('The trained or base model is missing, so the blind test cannot run.')
    config, cases = scorer_config(build.spec), []
    ask_trained, ask_base = chat_with(ctx, trained), chat_with(ctx, base)
    limit = answer_tokens(build.test_cases)
    for case in build.test_cases:
        messages = [{'role': 'user', 'content': case['input']}]
        base_answer, trained_answer = ask_base(messages, limit, 0.0), ask_trained(messages, limit, 0.0)
        base_score, base_passed = score(base_answer, case['expected'], build.spec['metric'], config)
        trained_score, trained_passed = score(trained_answer, case['expected'], build.spec['metric'], config)
        cases.append({**case, 'base_answer': base_answer, 'trained_answer': trained_answer, 'base_passed': bool(base_passed),
                      'trained_passed': bool(trained_passed), 'base_score': base_score, 'trained_score': trained_score})
        _mark(build, 'evaluate', 'running', f'{len(cases)} of {len(build.test_cases)} test cases scored.')
        build.save(update_fields=['steps', 'updated_at'])
    summary = verdict(cases)
    build.result = {**build.result, 'evaluation': summary, 'cases': cases}
    words = {'better': 'Training clearly helped', 'worse': 'Training made it worse', 'unclear': 'No clear difference'}[summary['outcome']]
    _next(build, 'evaluate', note=f'{words}: {summary["trained_passed"]} of {summary["cases"]} passed, base model {summary["base_passed"]}.')


def step_package(build, ctx):
    device = build.spec['device']
    note = ('Browser builds are not available yet; the model is served from this computer instead.' if device == 'browser'
            else 'Served as trained. Export a 4-bit file from Models when you need one for a device.')
    _next(build, 'package', 'skipped', note)


def step_deploy(build, ctx):
    from modelanvil.agent_access import tools
    from modelanvil.agent_access.tools import ToolError
    outcome = (build.result.get('evaluation') or {}).get('outcome')
    if build.deploy_policy == 'never':
        _next(build, 'deploy', 'skipped', 'Deploying was turned off for this build.')
        return
    if outcome != 'better':
        _next(build, 'deploy', 'skipped', 'Not deployed: the trained model did not clearly beat the base model on the blind test.')
        return
    try:
        tools.deploy_model(ctx, {'name': build.name, 'model_version': build.result['trained_model']})
    except ToolError as exc:
        raise StepError(exc.message) from None
    build.result = {**build.result, 'deployment': build.name}
    _next(build, 'deploy', note=f'Serving as "{build.name}". The previous version stays one click away.')


RUN = {'write': step_write, 'hold_out': step_hold_out, 'approve': step_approve, 'train': step_train,
       'evaluate': step_evaluate, 'package': step_package, 'deploy': step_deploy}


# ---------------------------------------------------------------------------
# Driving builds
# ---------------------------------------------------------------------------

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


def advance(build_pk, *, heavy=True):
    """Run one unit of work on a build. Returns the build after it, or None when nothing was done."""
    build = claim(build_pk, heavy=heavy)
    if build is None:
        return None
    if build.status == 'waiting' and build.step == 'approve' and not build.approved_at:
        ModelBuild.all_objects.filter(pk=build.pk).update(claimed_until=None)
        return None
    def cancelled():
        return ModelBuild.all_objects.filter(pk=build.pk, status='cancelled').exists()

    try:
        build.started_at = build.started_at or timezone.now()
        build.status = 'running'
        extend_key(build)
        RUN[build.step](build, context_for(build))
    except StepError as exc:
        # Cancelling revokes the key, so the step in flight usually fails next; that is the cancel, not a failure.
        if not cancelled():
            _mark(build, build.step, 'failed', str(exc))
            _finish(build, 'failed', str(exc))
    except Exception:  # noqa: BLE001 - a crashed step fails the build with a readable reason, never leaves it stuck
        if not cancelled():
            log.exception('model build %s failed on %s', build.build_id, build.step)
            message = f'ModelAnvil hit an internal error on the "{TITLES[build.step]}" step.'
            _mark(build, build.step, 'failed', message)
            _finish(build, 'failed', message)
    if build.status != 'cancelled' and cancelled():
        _mark(build, build.step, 'skipped', 'Cancelled.')
        _finish(build, 'cancelled')
    build.claimed_until = None
    build.save()
    return build


def run_due(*, limit=20, heavy=True):
    """Advance every active build once. Returns how many did work."""
    done = 0
    for pk in ModelBuild.all_objects.filter(status__in=ACTIVE).order_by('created_at').values_list('pk', flat=True)[:limit]:
        if advance(pk, heavy=heavy) is not None:
            done += 1
    return done
