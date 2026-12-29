"""What happened to one built model, newest first: when it was started, what each version learned and scored, and every change
of the live version with who made it, which version it replaced and why.

It is put together when the page is read, from the builds and from the deployment's memory (runners/model_memory.py), so nothing
is stored twice. It carries counts only: no question, answer or example ever appears here, also when the memory still has them.

* ``created``: always there, and always last.
* ``made``: a version finished. ``compared`` holds an earlier version's score only when both answered the same frozen test.
  ``test_changed`` says that the test is another one than before (``'yes'``), or that nobody can tell (``'unknown'``).
* ``live``: apps started to get another version. A change of settings is not one.
"""
from __future__ import annotations

import uuid
from datetime import timedelta

from django.utils.dateparse import parse_datetime

from modelanvil.builds import names
from modelanvil.builds.models import ModelBuild
from modelanvil.core.decision_report import BETTER
from modelanvil.runners.models import ModelVersion

SAME_MOMENT = timedelta(minutes=1)
AUTOMATIC = ('canary',)  # what a trial writes as the actor when it ends by itself
MADE, LIVE = range(2)  # the order of things that happened at the same moment


def of(model, builds, scores, rows):
    """``builds`` as the model page has them, ``scores`` by build pk, and ``rows``: {dataset revision pk: how many examples}."""
    more = {build.pk: build for build in ModelBuild.all_objects.filter(model=model).select_related('agent_key').only(
        'version', 'created_by', 'deploy_policy', 'result', 'agent_key__created_by')}
    memory = _memory(model.deployment)
    people = _people([entry.actor for entry in memory] + [build.created_by for build in more.values()])
    went_live = {}
    for entry in memory:
        went_live.setdefault(str(entry.version_uuid), entry.created_at)
    found = [*_made(builds, more, scores, rows, went_live), *_live(memory, builds, more, scores, people)]
    found.sort(key=lambda one: one[:2], reverse=True)
    first = min(builds, key=lambda build: build.version, default=None)
    # Versions of an older model can be joined to a newer one, and the story starts with the oldest thing in it.
    started = min([model.created_at, *(at for at, _, _ in found), *([first.created_at] if first else [])])
    found.append((started, None, {'kind': 'created', 'who': people.get(more[first.pk].created_by) if first else None}))
    return [{**entry, 'at': at.isoformat()} for at, _, entry in found]


def _memory(deployment):
    """Oldest first. A deployment from before the memory starts with what it served then; that is shown and not stored."""
    from modelanvil.runners import model_memory
    from modelanvil.runners.models import ModelMemoryEntry
    if deployment is None:
        return []
    entries = list(ModelMemoryEntry.all_objects.filter(deployment=deployment).order_by('created_at', 'pk'))
    start = None if entries else model_memory._start(deployment, deployment.model_version.model_version_id)
    return entries or ([start] if start else [])


def _made(builds, more, scores, rows, went_live):
    earlier = learned_before = None
    for build in sorted((one for one in builds if one.status == 'completed'), key=lambda one: one.version):
        score, test, examples = scores.get(build.pk), build.test_version, rows.get(build.dataset_revision)
        entry = {'kind': 'made', 'version': build.version, 'examples': examples, 'corrections': len((more[build.pk].result or {}).get('fixes') or []),
                 'examples_added': examples - learned_before if examples and learned_before and examples > learned_before else 0,
                 'test': {'name': test.suite.name, 'version': test.revision_no} if test else None,
                 'score': {'passed': score['trained_passed'], 'cases': score['cases']} if score else None, 'compared': None, 'test_changed': None}
        if score and earlier:
            before, before_score, before_test = earlier
            if not test or not before_test:
                entry['test_changed'] = 'unknown'
            elif test.digest != before_test.digest:
                entry['test_changed'] = 'yes'
            else:
                entry['compared'] = {'version': before, 'passed': before_score['trained_passed']}
        if score:
            earlier = build.version, score, test
        learned_before = examples or learned_before
        done = build.finished_at or build.created_at
        # A version goes live in the last step of its build, a moment before the build ends.
        live = went_live.get(str(build.output_version.model_version_id)) if build.output_version_id else None
        yield (min(done, live) if live and live >= build.created_at else done), MADE, entry


def _live(memory, builds, more, scores, people):
    by_version = {str(build.output_version.model_version_id): build for build in builds if build.output_version_id}
    strangers = {str(one) for entry in memory for one in (entry.version_uuid, entry.previous_version_uuid) if one and str(one) not in by_version}
    other = names.built_versions(strangers)
    there = {str(one) for one in ModelVersion.all_objects.filter(model_version_id__in=strangers).values_list('model_version_id', flat=True)} if strangers else set()
    technical, seen = {str(entry.version_uuid): entry.model_name for entry in memory}, set()

    def named(version_id):
        """One of this model's versions by its number, anything else by its name, and neither once it was deleted."""
        build = by_version.get(version_id)
        if build or version_id not in there:
            return {'version': build.version if build else None, 'name': None, 'deleted': not build}
        return {'version': None, 'deleted': False, 'name': names.text(other.get(version_id), technical.get(version_id, '')) or None}

    for entry in memory:
        version_id, learned = str(entry.version_uuid), entry.learned or {}
        build = by_version.get(version_id)
        why = _why(entry, more[build.pk], scores.get(build.pk), version_id not in seen) if build else _plain_why(entry)
        seen.add(version_id)
        who = people.get(entry.actor)
        if why['code'] == 'passed':  # the build's own key put it live, for the person who started the build
            who = people.get(more[build.pk].created_by) or who
        shown = {'kind': 'live', **named(version_id), 'how': entry.how, 'who': who, 'why': why,
                 'from': named(str(entry.previous_version_uuid)) if entry.previous_version_uuid else None}
        if learned.get('source') == 'self_improvement':
            gate = entry.scores or {}
            both = all(isinstance(gate.get(key), (int, float)) for key in ('candidate_accuracy', 'baseline_accuracy'))
            shown['learned'] = {'examples': learned.get('example_count'), 'corrections': learned.get('fix_count') or 0,
                                # Both sides answered the same protected test. One side alone would say nothing.
                                'scores': {'after': gate['candidate_accuracy'], 'base': gate['baseline_accuracy'], 'cases': gate.get('sample_count')} if both else None}
        yield entry.created_at, LIVE, shown


def _plain_why(entry):
    if entry.how in ('rollback', 'start'):
        return {'code': entry.how}
    if (entry.learned or {}).get('source') == 'self_improvement':
        return {'code': 'improved'}
    return {'code': 'trial' if entry.how == 'canary' else 'chosen'}


def _why(entry, build, score, first_time):
    """The reason on record. A version put live by hand has none, and then the page says only that a person chose it."""
    plain, result = _plain_why(entry), build.result or {}
    if plain['code'] != 'chosen':
        return plain
    used = result.get('used') or {}
    at = parse_datetime(used.get('at') or '')
    if at and abs(at - entry.created_at) < SAME_MOMENT:
        return {'code': 'compared', 'outcome': used.get('outcome'), 'against': used.get('instead_of') or (score or {}).get('against_version')}
    if first_time and result.get('used_anyway'):
        return {'code': 'unproven', 'outcome': result['used_anyway']}
    if first_time and result.get('deployment') and not used and build.deploy_policy != 'never' and (score or {}).get('outcome') == BETTER:
        return {'code': 'passed'}
    return plain


def _people(actors):
    """{recorded actor: ``{'kind', 'name', 'agent'}``}. Records hold the id of a person or a key, and older ones a name. No addresses."""
    from modelanvil.identity.models import ApiKey, User
    ids = {}
    for actor in {one for one in actors if one}:
        try:
            ids[actor] = uuid.UUID(actor)
        except ValueError:
            pass
    keys = {key.pk: key for key in ApiKey.objects.filter(pk__in=ids.values()).select_related('created_by', 'agent_grant__client')} if ids else {}
    users = User.objects.in_bulk([one for one in ids.values() if one not in keys]) if ids else {}

    def person(user, agent=''):
        name = (user.name or '').strip() if user else ''
        return {'kind': 'person', 'name': '' if '@' in name else name, 'agent': agent}

    found = {}
    for actor in {one for one in actors if one}:
        key, user = keys.get(ids.get(actor)), users.get(ids.get(actor))
        if key:
            grant = getattr(key, 'agent_grant', None)
            found[actor] = person(key.created_by, grant.client.name if grant else '') if key.created_by else {'kind': 'key', 'name': key.name, 'agent': ''}
        elif user:
            found[actor] = person(user)
        elif actor in AUTOMATIC:
            found[actor] = {'kind': 'automatic', 'name': '', 'agent': ''}
        elif actor not in ids and '@' not in actor:
            found[actor] = {'kind': 'person', 'name': actor, 'agent': ''}
    return found
