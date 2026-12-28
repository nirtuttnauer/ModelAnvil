"""The corrections that belong to a model: which wait, which the next version learns and which a version already learned.

A fix is a saved chat example with a link to one model. Examples saved before there were links stay with nobody until a
person gives them to a model.
"""
from __future__ import annotations

from modelanvil.builds import corrections
from modelanvil.builds.models import ACTIVE, ModelBuild, ModelFix

WAITING, CHOSEN, BUILDING, USED = 'waiting', 'chosen', 'building', 'used'
SHOWN = 200  # examples without a model that are listed one by one


def link(model, example, *, report=None):
    return ModelFix.all_objects.create(tenant_id=example.tenant_id, model=model, example=example, report_id=report)


def question(example):
    return next((m['content'] for m in reversed(example.messages) if m.get('role') == 'user'), '')


def answer(example):
    return example.messages[-1]['content'] if example.messages and example.messages[-1].get('role') == 'assistant' else ''


def turns(example):
    return sum(m.get('role') == 'user' for m in example.messages)


def learned_by(model):
    """``{fix id: [(version, build pk, still building)]}``, oldest first, for the fixes that this model's builds trained on or are
    about to. A build that failed or was cancelled before it had a result is not in it, so its fixes are free again."""
    found = {}
    builds = ModelBuild.all_objects.filter(model=model, result__has_key='fixes').order_by('version')
    for pk, version, status, again, taken in builds.values_list('pk', 'version', 'status', 'result__comparing_again', 'result__fixes'):
        done = status == 'completed' or bool(again)
        if done or status in ACTIVE:
            for fix in taken:
                found.setdefault(fix['id'], []).append((version, pk, not done))
    return found


def state_of(fix, learned):
    """``(state, version)``: the version that learned it or is learning it, when there is one."""
    builds = learned.get(str(fix.example.example_id)) or []
    if building := next((version for version, _, busy in builds if busy), None):
        return BUILDING, building
    if builds:
        return USED, builds[-1][0]
    return CHOSEN if fix.chosen else WAITING, None


def of_model(model):
    return ModelFix.all_objects.filter(model=model).select_related('example')


def view(model):
    """What the model page shows: every fix with its state, newest first, and how many are in each."""
    from modelanvil.runners.models import FailureReport
    rows, learned = list(of_model(model)), learned_by(model)
    kept = set(FailureReport.all_objects.filter(project=model.project_id, failure_id__in=[fix.report_id for fix in rows if fix.report_id]).values_list('failure_id', flat=True))
    counts, shown = dict.fromkeys((WAITING, CHOSEN, BUILDING, USED), 0), []
    for fix in reversed(rows):
        state, version = state_of(fix, learned)
        counts[state] += 1
        shown.append({'id': str(fix.example.example_id), 'message': question(fix.example), 'answer': answer(fix.example), 'turns': turns(fix.example),
                      'state': state, 'version': version, 'report_id': str(fix.report_id) if fix.report_id in kept else None, 'created_at': fix.created_at})
    return {'fixes': shown, 'counts': counts, 'unassigned': unassigned(model.project_id)}


def without_model(project_id):
    from modelanvil.runners.models import ChatExample
    return ChatExample.all_objects.filter(project=project_id, model_fix=None)


def unassigned(project_id):
    """Saved examples no model has: how many there are under each name they were saved with, and the newest one by one."""
    groups, rows = {}, without_model(project_id).order_by('-created_at')
    for name in rows.values_list('model_name', flat=True):
        groups[name] = groups.get(name, 0) + 1
    return {'groups': [{'name': name, 'count': count} for name, count in sorted(groups.items(), key=lambda item: (-item[1], item[0]))],
            'examples': [{'id': str(row.example_id), 'from': row.model_name, 'message': question(row), 'answer': answer(row), 'created_at': row.created_at}
                         for row in rows[:SHOWN]]}


def refused(example, build):
    """Why this model can't learn a saved example, or ''. The same rules as for a correction in the Inbox."""
    if not question(example).strip() or not answer(example).strip():
        return 'It has no message or no answer.'
    known = corrections.answers(build, '')
    if known and corrections.label_in(answer(example), known['labels']) is None:
        return f'"{answer(example).strip()[:80]}" is not one of this model\'s labels.'
    match = corrections.repeats_test(build, [m['content'] for m in example.messages if m.get('role') == 'user']) if build else None
    if match:
        near = '' if match['exact'] else 'nearly '
        return f'It is {near}the same as case {match["case"]} of "{match["test"]}", and a model may not train on its own test.'
    return ''


def assign(model, examples):
    """Give saved examples to a model. Returns ``(added, [{'id', 'message', 'reason'}])``: what it can't learn stays without a model."""
    builds = ModelBuild.all_objects.filter(model=model).select_related('project', 'test_version__suite').order_by('-version')
    build = builds.filter(test_version__isnull=False).first() or builds.first()
    added, left = 0, []
    for example in examples:
        if reason := refused(example, build):
            left.append({'id': str(example.example_id), 'message': question(example), 'reason': reason})
        else:
            link(model, example)
            added += 1
    return added, left
