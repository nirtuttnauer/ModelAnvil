"""The next version of a model: the rows its last version learned from, plus the corrections a person chose for it.

``plan_for`` works out what a next version would train on and ``start`` builds exactly that; ``use`` makes a finished one live
once a person decides to. ``combine`` decides what the next version trains on. It reads and writes nothing, so the same rows, corrections and
choices always give the same answer, and the preview shows exactly what the build then does.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

from django.db import transaction
from django.utils import timezone

from modelanvil.builds import asking, corrections, fixed_tests, fixes, homes, keys, own_data, pipeline, progress, sent, source_rows, teachers, verdicts
from modelanvil.builds.models import ACTIVE, BuiltModel, ModelBuild
from modelanvil.data.copies import Copies, same_words

# What a person can answer when a correction contradicts an earlier row.
CORRECTION, EARLIER, BOTH = 'correction', 'earlier', 'both'


def combine(rows, fixes, *, version, tested, settled, fits, sorting):
    """Put corrections into the rows a version was trained on, without copies and without contradictions.

    ``rows`` come from ``own_data.rows_of`` and ``version`` is the number of the version that learned them. ``fixes`` are
    ``{'id', 'input', 'answer', 'turns'}``, oldest first; ``tested`` every message the model's blind test asks; ``settled``
    the person's answers, ``{fix id: CORRECTION, EARLIER or BOTH}``; ``fits(row)`` whether a row is short enough to train on.

    Returns ``rows`` to train on, each with its ``source``; ``replaced`` earlier rows with the correction that took their
    place; ``left_out`` rows and corrections with a reason; ``included`` fix ids the version learns, also when an earlier row
    already taught the same; and ``conflicts``, of which every one without a ``choice`` must be settled before training.
    """
    repeats = own_data.repeating(rows, tested)
    known = Copies([*tested, *(row['input'] for row in rows), *(fix['input'] for fix in fixes)])
    groups = {row['group'] for row in rows if row['row'] in repeats}
    kept, left_out, replaced, conflicts, included = [], [], [], [], []
    for row in rows:
        item = {**{key: row[key] for key in ('input', 'answer', 'group', 'mark')}, 'source': {'kind': 'version', 'version': version, 'row': row['id']}}
        if row['group'] in groups:
            left_out.append({**item, 'reason': 'repeats_test'})
        else:
            kept.append(item)
    for fix in fixes:
        item = {'input': fix['input'], 'answer': fix['answer'], 'group': f'fix:{fix["id"]}', 'mark': {'by': 'corrected'}, 'source': {'kind': 'fix', 'id': fix['id']}}
        reason = ('conversation' if fix['turns'] > 1 else 'repeats_test' if any(known.repeats(fix['input'], case) for case in tested)
                  else '' if fits(item) else 'too_long')
        if reason:
            left_out.append({**item, 'reason': reason})
            continue
        near = [row for row in kept if known.repeats(row['input'], fix['input'])]
        same = [row for row in near if same_words(row['input'], fix['input'])]
        if any(row['answer'] == fix['answer'] for row in same):
            left_out.append({**item, 'reason': 'already_there'})
            included.append(fix['id'])
            continue
        # Two written replies to nearly the same message can both be good; two labels for it usually can't.
        against = [row for row in near if row['answer'] != fix['answer'] and (sorting or row in same)]
        if against:
            choice = settled.get(fix['id'])
            if choice not in (CORRECTION, EARLIER) and not (choice == BOTH and not same):
                choice = None
            conflicts.append({'fix': fix['id'], 'input': fix['input'], 'answer': fix['answer'], 'same': bool(same), 'choice': choice,
                              'earlier': [{key: row[key] for key in ('input', 'answer', 'source')} for row in against]})
            if choice is None:
                continue
            if choice == EARLIER:
                left_out.append({**item, 'reason': 'earlier_kept'})
                continue
            if choice == CORRECTION:
                teacher = next((row['mark']['teacher'] for row in same if (row['mark'] or {}).get('teacher')), None)
                if teacher:  # the question is still the teacher's, with its terms
                    item['mark'] = {'by': 'corrected', 'teacher': teacher}
                replaced += [{**row, 'by': fix['id']} for row in against]
                included = [done for done in included if done not in {row['source'].get('id') for row in against}]
                kept = [row for row in kept if not any(row is gone for gone in against)]
        if beside := next((row for row in near if any(row is other for other in kept)), None):
            item['group'] = beside['group']  # near copies stay on one side when a tenth is set aside to check progress
        kept.append(item)
        included.append(fix['id'])
    return {'rows': kept, 'replaced': replaced, 'left_out': left_out, 'included': included, 'conflicts': conflicts}


# ---------------------------------------------------------------------------
# What a next version starts from
# ---------------------------------------------------------------------------

MORE_ROWS = (0, 12, 24, 48)  # how many extra rows a person can ask a teacher to write
FEW_FIXES = 10  # fewer than this, and the person is told that the result may not change


class NextVersionError(ValueError):
    """A next version that can't be planned, started or used; the message says why."""


class PlanChanged(NextVersionError):
    """The plan is not the one the person saw. They look at it again first."""


def finished(model):
    return ModelBuild.all_objects.filter(model=model, status='completed', output_version__isnull=False)


def live_model(model):
    """The registered model apps get an answer from now, or None."""
    return model.deployment.model_version if model.deployment_id else None


def base_of(model):
    """The version a next one is built from: the live one, else the newest finished one. None when the model has neither."""
    live = live_model(model)
    return ((finished(model).filter(output_version=live).first() if live else None)
            or finished(model).select_related('output_version', 'test_version__suite').order_by('-version').first())


def opponent_of(model):
    """What a next version is compared with, pinned when its build starts: the live version, else the newest finished one.

    ``version`` is None when somebody pointed the deployment at a model that is not a version of this one."""
    live = live_model(model)
    if live:
        build = ModelBuild.all_objects.filter(model=model, output_version=live).first()
        return {'kind': 'live', 'model': str(live.model_version_id), 'version': build.version if build else None}
    base = base_of(model)
    return {'kind': 'previous', 'model': str(base.output_version.model_version_id), 'version': base.version} if base else None


def follow(build, model):
    """Make an unsaved build the next version of a model that already has one: compared with it, and never live by itself."""
    if compared := opponent_of(model):
        build.previous, build.deploy_policy = base_of(model), 'never'
        build.result = {**build.result, 'compared': compared}


def ancestors(build):
    """The build and every version its training rows came from."""
    seen = {}
    while build and build.pk not in seen:
        seen[build.pk] = build
        build = ModelBuild.all_objects.filter(pk=build.previous_id).only('pk', 'previous').first() if build.previous_id else None
    return set(seen)


def wanted_fixes(model, base):
    """The chosen fixes the base has not learned yet and no build is learning now, oldest first, as ``combine`` takes them."""
    learned, before = fixes.learned_by(model), ancestors(base)
    found = []
    for fix in fixes.of_model(model).filter(chosen=True):
        if any(busy or pk in before for _, pk, busy in learned.get(str(fix.example.example_id)) or []):
            continue
        text = own_data.clean(fixes.answer(fix.example))
        found.append({'id': str(fix.example.example_id), 'input': own_data.clean(fixes.question(fix.example)), 'turns': fixes.turns(fix.example),
                      'answer': (corrections.label_in(text, base.spec['labels']) or text) if base.spec['task'] in own_data.SORTING else text})
    return found


def rows_behind(build):
    """``(dataset version, its rows)`` that a finished build was trained on."""
    from modelanvil.data.prepared import prepared_manifest
    from modelanvil.artifacts.models import DatasetRevision
    revision = DatasetRevision.all_objects.filter(pk=build.dataset_revision, tenant_id=build.tenant_id).select_related('manifest_artifact').first()
    try:
        if revision is None:
            raise ValueError
        with source_rows.acting_for(build):
            return revision, own_data.rows_of(prepared_manifest(revision))
    except (ValueError, OSError):
        raise NextVersionError(f'The training rows of version {build.version} are no longer available, so a next version cannot start from them.') from None


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------

def extra_rows(spec, wanted):
    """How many of the extra rows a teacher writes for each label, or for a job without labels."""
    if not wanted:
        return {}
    if spec['task'] not in own_data.SORTING:
        return {'help': wanted}
    return dict(Counter(spec['labels'][n % len(spec['labels'])] for n in range(wanted)))


def minutes_for(base, rows, before, advice):
    """``{'low', 'high', 'measured'}``: from the time this computer spent on the version before it, else from the training advice."""
    spent = (base.work or {}).get('seconds') or {}
    if spent.get('train') and spent.get('evaluate') and before:
        total = (spent['train'] * rows / before + spent['evaluate'] * 1.5) / 60  # three models answer the test instead of two
        return {'low': max(1, round(total * 0.8)), 'high': max(2, round(total * 1.25)), 'measured': True}
    return {'low': advice['minutes'][0], 'high': max(advice['minutes']), 'measured': False} if advice and advice.get('minutes') else None


def plan_for(model, *, settled=None, more_rows=0, teacher=None):
    """Everything a person decides on before a next version starts. It changes nothing, and the same state gives the same plan.

    ``digest`` names exactly this plan; ``start`` refuses any other. ``teacher`` is a choice from ``teachers.choose``."""
    from modelanvil.runners import model_spec
    from modelanvil.runners.training.managed import guided_limit, guided_tokenizer, host_status
    base = base_of(model)
    if base is None:
        raise NextVersionError('This model has no finished version to start from yet.')
    if more_rows not in MORE_ROWS:
        raise NextVersionError(f'Ask for {", ".join(map(str, MORE_ROWS))} more rows.')
    if not base.test_cases:
        raise NextVersionError(f'Version {base.version} has no blind test, so a next version could not be compared with it.')
    spec, revision, rows = base.spec, *rows_behind(base)
    fits, _ = own_data.length_check(guided_tokenizer(), spec['language'], guided_limit())
    tested, compared = fixed_tests.kept_apart(base), opponent_of(model)
    made = combine(rows, wanted_fixes(model, base), version=base.version, tested=tested, settled=settled or {}, fits=fits, sorting=spec['task'] in own_data.SORTING)
    fill, cases = extra_rows(spec, more_rows), fixed_tests.cases_of(base.test_version) if base.test_version_id else base.test_cases
    split = {'file_rows': len(rows), 'train': len(made['rows']), 'test': 0, 'teacher': more_rows, 'dropped': {}}
    fixed = {'version': base.test_version.revision_no if base.test_version_id else 1,
             'name': base.test_version.suite.name if base.test_version_id else f'Blind test of {base.name}', 'cases': len(cases)}
    planned = model_spec.plan(spec, host_status(), model_spec.guided_base(), pipeline.writing_pace(model.project_id), teachers.in_plan(teacher) if teacher else None,
                              'never', own={'split': split, 'difference': None}, fixed=fixed)
    words = {'approve': {'title': 'Use the approved test', 'automatic': True, 'detail': 'Nothing to check: this test was approved before and has not changed.'},
             'write': {} if more_rows else {'detail': 'Not needed: the earlier rows and your fixes are enough, so no teacher model is used.'},
             'evaluate': {'title': f'Compare it with {verdicts.versus(compared)}', 'detail': 'The base model, that version and the new one answer the same blind test on this computer.'},
             'deploy': {'title': 'You choose what goes live', 'automatic': False, 'detail': 'A next version never goes live by itself.'}}
    planned['steps'] = [{**step, **words.get(step['id'], {})} for step in planned['steps']]
    open_conflicts = sum(conflict['choice'] is None for conflict in made['conflicts'])
    content = {'base': str(base.build_id), 'rows': [[row['input'], row['answer'], row['source']] for row in made['rows']], 'included': made['included'],
               'conflicts': made['conflicts'], 'left_out': [[row['source'], row['reason']] for row in made['left_out']], 'test': fixed_tests.digest(cases),
               'compared': compared, 'more_rows': more_rows, 'teacher': (teacher or {}).get('model', '')}
    return {'digest': hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            'base': base, 'revision': revision, 'compared': compared, 'combined': made, 'fill': fill, 'split': split, 'test': fixed, 'cases': cases,
            'plan': planned, 'open_conflicts': open_conflicts, 'minutes': minutes_for(base, len(made['rows']) + more_rows, len(rows), planned['advice']),
            'ready': not open_conflicts and len(made['rows']) >= own_data.LEAST_ROWS and bool(made['included'] or more_rows)}


def view(model, plan):
    """The plan as the app and agents get it."""
    made, base = plan['combined'], plan['base']
    added = [row for row in made['rows'] if row['source']['kind'] == 'fix']
    outcome = {row['source']['id']: row['reason'] for row in made['left_out'] if row['source']['kind'] == 'fix'}
    outcome.update({row['source']['id']: 'replaced_by_fix' for row in made['replaced'] if row['source']['kind'] == 'fix'})
    return {'digest': plan['digest'], 'version': model.last_version + 1, 'base': {'build_id': str(base.build_id), 'version': base.version}, 'compared': plan['compared'],
            'job': {key: base.spec[key] for key in ('task', 'labels', 'language')}, 'test': plan['test'], 'base_model': plan['plan']['base_model']['name'],
            'rows': {'before': plan['split']['file_rows'], 'kept': len(made['rows']) - len(added), 'fixes': len(added), 'more': plan['split']['teacher'],
                     'total': len(made['rows']) + plan['split']['teacher']},
            'fixes': len(made['included']), 'few_fixes': 0 < len(made['included']) < FEW_FIXES,
            'added': [{'id': row['source']['id'], 'message': row['input'], 'answer': row['answer']} for row in added],
            'replaced': [{'message': row['input'], 'answer': row['answer'], 'source': row['source'], 'by': row['by']} for row in made['replaced']],
            'left_out': [{'message': row['input'], 'answer': row['answer'], 'source': row['source'], 'reason': row['reason']} for row in made['left_out']],
            'conflicts': made['conflicts'], 'open_conflicts': plan['open_conflicts'], 'minutes': plan['minutes'], 'ready': plan['ready'],
            'steps': plan['plan']['steps'], 'more_rows_choices': list(MORE_ROWS)}


def running(model, digest):
    """The build that a click a moment ago already started from this plan, or None."""
    return ModelBuild.all_objects.filter(model=model, status__in=ACTIVE, result__plan_digest=digest).first()


def draft_build(model, plan, *, teacher, host, created_by):
    """The unsaved build of a plan. Its rows are the ones the person saw, so nothing that changes later changes them."""
    from modelanvil.identity.models import Project
    base, made = plan['base'], plan['combined']
    if not plan['ready']:
        raise NextVersionError('Settle every contradiction first.' if plan['open_conflicts'] else
                               'There is nothing new to learn. Choose at least one fix, or ask for more rows.')
    steps = pipeline.initial_steps(base.spec['task'])
    for step in steps:
        step['title'] = {'test': 'Use the approved blind test', 'evaluate': f'Compare with {verdicts.versus(plan["compared"])}', 'deploy': 'You choose what goes live'}.get(step['id'], step['title'])
    build = ModelBuild(tenant_id=model.tenant_id, project=Project.all_objects.get(pk=model.project_id), model=model, previous=base, name=homes.build_name(model),
                       spec={**base.spec, 'name': homes.build_name(model)}, plan=plan['plan'], work={'seconds': {}}, steps=steps, step=steps[0]['id'],
                       review='skip', deploy_policy='never', teacher_model=teacher['model'], teacher_choice=teacher, sent=sent.empty(), host=host, created_by=created_by)
    build.result = {'compared': plan['compared'], 'plan_digest': plan['digest'], 'split': {**plan['split'], 'teacher': 0, 'fill': plan['fill']},
                    'rows': made['rows'], 'replaced': made['replaced'], 'left_out': made['left_out'],
                    'fixes': [fix for fix in wanted_fixes(model, base) if fix['id'] in set(made['included'])]}
    return build


def start(build, plan, *, check):
    """Save the build of a plan, once. ``check()`` makes the plan again while the model is locked; it must still be the same.

    Returns ``(build, whether this call started it)``."""
    with transaction.atomic():
        model = BuiltModel.all_objects.select_for_update().get(pk=build.model_id)
        if already := running(model, plan['digest']):
            return already, False
        if check(model)['digest'] != plan['digest']:
            raise PlanChanged('Something changed since you looked at this plan. Look at it again, then start.')
        base = plan['base']
        if not base.test_version_id:  # approved before tests were kept as fixed versions
            fixed_tests.freeze(base)
            ModelBuild.all_objects.filter(pk=base.pk).update(test_version=base.test_version)
        pipeline.use_version(build, base.test_version)
        build.save()
        return build, True


def training_rows(build):
    """``(rows, how many repeat a test)``: the planned rows, checked once more against every test of this model."""
    rows = [{**row, 'row': number} for number, row in enumerate(build.result['rows'])]
    repeats = own_data.repeating(rows, fixed_tests.kept_apart(build))
    return [row for row in rows if row['row'] not in repeats], len(repeats)


# ---------------------------------------------------------------------------
# Deciding what goes live
# ---------------------------------------------------------------------------

def decision(build):
    """What a person can decide about a finished next version, or None for a first version or an unfinished one."""
    compared = (build.result or {}).get('compared')
    if not compared or build.status != 'completed' or not build.output_version_id:
        return None
    live, mine = live_model(build.model), build.output_version_id
    number = ModelBuild.all_objects.filter(model=build.model_id, output_version=live).values_list('version', flat=True).first() if live else None
    try:
        name = homes.serving_name(build.model)
    except homes.NameTaken:
        name = build.model.app_name  # choosing this version says who has the name
    return {'name': name, 'live': live is not None and live.pk == mine, 'live_version': number, 'something_live': live is not None,
            # The result is about another version than the one it would replace, so it says nothing about this switch.
            'compare_again': bool(live and live.pk != mine and compared.get('model') != str(live.model_version_id)),
            'kept': (build.result or {}).get('kept'),
            'stopped': (build.result or {}).get('comparison_stopped')}  # why the last new comparison did not finish


def waits_for_choice(build):
    """Whether a person still has to say if this finished next version goes live. One that was live before was already chosen."""
    result = build.result or {}
    if not result.get('compared') or build.status != 'completed' or not build.output_version_id or result.get('kept') or result.get('used'):
        return False
    live = live_model(build.model)
    return live is None or live.pk != build.output_version_id


def standings(builds):
    """{build pk: where each finished version stands now}, for a list of builds, newest first, that holds every later version of its models.

    ``result['deployment']`` only says that a version once went live, so what answers apps now is read from the deployments
    and from the trials that run on a part of their requests, as in ``homes.is_live``."""
    from modelanvil.runners.models import DeploymentCanary, ModelDeployment
    newest, found = {}, {}
    made = {build.output_version_id for build in builds if build.output_version_id}
    names = dict(ModelDeployment.all_objects.filter(model_version__in=made).order_by('-name').values_list('model_version', 'name'))
    trials = dict(DeploymentCanary.all_objects.filter(candidate_version__in=made, status='running').order_by('pk').values_list('candidate_version', 'percent'))
    for build in builds:
        if build.status != 'completed':
            continue
        newest[build.model_id] = max(newest.get(build.model_id, 0), build.version)
    for build in builds:
        if build.status != 'completed':
            continue
        live, result = live_model(build.model), build.result or {}
        if live and live.pk == build.output_version_id:
            found[build.pk] = {'state': 'live', 'name': build.model.deployment.name}
        elif build.output_version_id in names:  # under a name that is not this model's own
            found[build.pk] = {'state': 'live', 'name': names[build.output_version_id]}
        elif build.output_version_id in trials:
            found[build.pk] = {'state': 'trying', 'name': None, 'percent': trials[build.output_version_id]}
        elif build.version == newest[build.model_id] and waits_for_choice(build):
            found[build.pk] = {'state': 'waiting', 'name': None}
        elif result.get('deployment'):
            found[build.pk] = {'state': 'was_live', 'name': None}
        else:
            found[build.pk] = {'state': 'kept_other' if result.get('kept') else 'not_live', 'name': None}
    return found


def compare_again(build):
    """Score a finished version again, now against the version that is live. Its earlier result stays until the new one is there."""
    found = decision(build)
    if not found or not found['compare_again']:
        raise NextVersionError('This version was already compared with the one that is live.')
    compared = opponent_of(build.model)
    build.result = {**{key: value for key, value in build.result.items() if key not in ('answers', 'answers_on_cpu', 'answer_seconds', 'kept', 'comparison_stopped')},
                    'comparing_again': {'compared': build.result['compared']}, 'compared': compared}
    for step in build.steps:
        if step['id'] == 'evaluate':
            step.update(state='pending', note='', title=f'Compare with {verdicts.versus(compared)}', started_at=None, finished_at=None)
    build.status, build.step, build.error, build.finished_at, build.claimed_until = 'running', 'evaluate', '', None, None


def keep_current(build, *, actor):
    """Record that a person looked and stays with the live version. The new one can still be tried and used later."""
    found = decision(build)
    if not found or found['live']:
        raise NextVersionError('There is no decision to make about this version.')
    build.result = {**build.result, 'kept': {'version': found['live_version'], 'by': actor, 'at': timezone.now().isoformat()}}


def answers_one_case(build):
    """Load the new version and let it answer one test case. Raises ``NextVersionError`` when it can't, before anything changed."""
    from modelanvil.agent_access.tools import ToolError
    from modelanvil.runners.capabilities import model_capabilities
    chat = model_capabilities(build.output_version)['chat']
    if not chat['eligible']:
        raise NextVersionError(f'Version {build.version} cannot answer yet: {chat["reason"]} Nothing was changed.')
    build.agent_key = keys.issue_key(build)
    try:
        ask = asking.chat_with(asking.context_for(build), str(build.output_version.model_version_id))
        reply = ask([{'role': 'user', 'content': build.test_cases[0]['input']}], 32, 0.0)  # enough to see that it answers
    except progress.Paused:
        raise NextVersionError('This computer is busy with another model, so the new version could not be tried. Try again in a moment. Nothing was changed.') from None
    except ToolError as exc:
        raise NextVersionError(f'Version {build.version} did not load, so nothing was changed. {asking.said(exc)}') from None
    finally:
        keys.revoke_key(build)
    before = next(iter(build.result.get('cases') or []), {}).get('trained_answer') or ''
    if before.strip() and not reply.strip():
        raise NextVersionError(f'Version {build.version} gave an empty answer to a case it answered in the blind test, so nothing was changed.')


def use(build, *, caller, by):
    """Point the model's name for apps at this version. Keys, name and settings stay. The caller holds the build's row."""
    from modelanvil.runners.go_live import go_live
    from modelanvil.runners.models import ModelDeployment
    found, outcome = decision(build), (verdicts.evaluation_of(build) or {}).get('outcome')
    if not found:
        raise NextVersionError('Only a finished next version can be used here.')
    if found['live']:
        raise NextVersionError(f'Version {build.version} is already live.')
    if found['compare_again']:
        raise PlanChanged('Another version went live since this one was compared. Compare them again first.')
    name = homes.serving_name(build.model)
    now = ModelDeployment.all_objects.filter(project=build.project_id, name=name).first()
    settings = {key: getattr(now, key) for key in ('system_prompt', 'temperature', 'max_tokens')} if now else asking.request_settings(build.test_cases)
    try:
        item, _ = go_live(caller, project=build.project, name=name, version=build.output_version, build=build, **settings,
                          record={'version': build.version, 'outcome': outcome or 'not_scored', 'instead_of': found['live_version']})
    except ValueError as exc:
        raise NextVersionError(str(exc)) from None
    build.result = {**{key: value for key, value in build.result.items() if key != 'kept'}, 'deployment': name,
                    'used': {'by': by, 'at': timezone.now().isoformat(), 'outcome': outcome, 'instead_of': found['live_version']}}
    build.model = BuiltModel.all_objects.get(pk=build.model_id)  # it may only now have a deployment
    progress.mark(build, 'deploy', 'done', f'Live as "{name}", chosen by {by["name"]}.')
    return item
