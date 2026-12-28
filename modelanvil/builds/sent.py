"""What a build sent outside this computer: who received it, why, how many calls and when. Never the text itself.

The one place that asks a connected model (runners/external_inference.py) hands every attempt to ``recorder(build)``, which
writes it down before anything is sent. So an attempt that fails, is asked again or is cut off by a crash still counts.

``ModelBuild.sent`` is empty for builds started before this existed. Those are shown as not recorded, never as "nothing".
"""
from __future__ import annotations

import uuid
from contextlib import contextmanager
from contextvars import ContextVar

from django.utils import timezone

# A test message before the start says nothing about the build, so it carries none of its parts.
WRITING, CHECKING, TESTING = 'writing', 'checking', 'testing'
NOT_RECORDED, NOTHING, SENT = 'not_recorded', 'nothing', 'sent'
_purpose = ContextVar('build_call_purpose', default=WRITING)
_again = ContextVar('build_call_again', default=False)


def empty():
    """What a new build starts with: it is being recorded, and nothing was sent yet."""
    return {'calls': [], 'downloads': []}


@contextmanager
def _during(variable, value):
    token = variable.set(value)
    try:
        yield
    finally:
        variable.reset(token)


def purpose(value):
    """Say what the calls made inside are for."""
    return _during(_purpose, value)


def asking_again(value):
    """Whether the calls made inside repeat a question that failed."""
    return _during(_again, value)


def _kinds(spec):
    """The parts of the description a teacher's prompts carry for this build (builds/teacher.py)."""
    from modelanvil.runners.model_spec import teacher_brief
    present = {'rules': teacher_brief(spec)['rules'].strip(), 'labels': spec['labels']}
    return ['description', *(kind for kind in ('rules', 'labels') if present[kind]), 'examples']


def recorder(build):
    """A context manager around one call to a connected model, or None for a build whose earlier calls were not recorded."""
    from modelanvil.builds.teachers import provider_of
    if not build.sent:
        return None

    def save(row):
        build.sent = {**build.sent, 'calls': [row if _same(item, row) else item for item in build.sent['calls']]
                      + ([] if any(_same(item, row) for item in build.sent['calls']) else [row])}
        type(build).all_objects.filter(pk=build.pk).update(sent=build.sent)

    @contextmanager
    def record(target):
        provider, host = provider_of(target)
        now = timezone.now().isoformat()
        row = {'provider': provider, 'host': host, 'model': target['name'], 'upstream_model': target['model'], 'purpose': _purpose.get(),
               'kinds': [] if _purpose.get() == TESTING else _kinds(build.spec), 'calls': 0, 'failed': 0, 'retries': 0, 'first_at': now}
        row = next((dict(item) for item in build.sent['calls'] if _same(item, row)), row)
        row.update(calls=row['calls'] + 1, retries=row['retries'] + _again.get(), last_at=now)
        save(row)
        whole = []
        try:
            yield lambda: whole.append(True)
        finally:
            # Whoever reads the answer may close it quietly after a problem, so anything short of a whole answer failed.
            if not whole:
                save({**row, 'failed': row['failed'] + 1})
    return record


def _same(one, other):
    return all(one[key] == other[key] for key in ('host', 'model', 'upstream_model', 'purpose'))


def used_model(build, version_id):
    """Note a model on this computer whose files are published on Hugging Face. Fetching them sends none of the build's text,
    so they are listed apart from the calls."""
    from modelanvil.runners.models import ModelVersion
    try:
        version = ModelVersion.all_objects.filter(tenant_id=build.tenant_id, model_version_id=uuid.UUID(str(version_id))).first() if build.sent else None
    except ValueError:
        return  # an id that is not one of the stored models
    source = (version.metadata or {}).get('source') if version else None
    if not isinstance(source, dict) or not source.get('repo_id') or not source.get('revision'):
        return  # its files were added by hand, or made here
    found = {'name': source['repo_id'], 'revision': source['revision'], 'host': 'huggingface.co'}
    if found not in build.sent['downloads']:
        build.sent = {**build.sent, 'downloads': [*build.sent['downloads'], found]}


def shown(build):
    """The record as people and agents read it."""
    if not build.sent:
        return {'state': NOT_RECORDED, 'calls': [], 'downloads': []}
    return {'state': SENT if build.sent['calls'] else NOTHING, **build.sent}
