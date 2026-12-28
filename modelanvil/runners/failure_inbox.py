"""Failure inbox: bad answers from deployed models, each one click away from a fix or a test.

A failure arrives three ways:

* ``app``: your app reports a reply its user marked as bad (``POST /api/v1/failures/``).
* ``chat``: someone in ModelAnvil marks a reply as bad in Chat.
* ``auto``: a deployment with ``catch_failures`` on flags replies that are empty, cut off at the
  length limit, or stuck repeating themselves. Nothing else is stored for those calls.

Each failure is resolved once, into exactly one place:

* ``train``: the corrected reply becomes a chat training example.
* ``test``: the question becomes a case in a regression test set.

Never both. A question you train on cannot also be a fair test, so the inbox refuses a fix whose
question is already a test case, and a test whose question is already a training example. The blind test of
the build that made the model counts too, also when the question only comes close to one of its cases.

A model that sorts into labels is corrected with one of its labels; ``builds.corrections`` knows them.
Every row expires after the project's measurement retention period. An expired row is hidden at once and removed by
the clean-up service (``modelanvil.ops.cleanup``).
"""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import timedelta

from django.db import transaction
from django.db.models import F
from django.utils import timezone

logger = logging.getLogger(__name__)

SOURCES = ('app', 'chat', 'auto')
REASONS = ('wrong', 'unhelpful', 'unsafe', 'off_topic', 'format', 'too_long', 'truncated', 'empty', 'repeating', 'other')
AUTO_REASONS = ('empty', 'truncated', 'repeating')
STATUSES = ('new', 'trained', 'tested', 'dismissed')
MAX_OPEN = 2000
MAX_REPLY_CHARS = 20_000
MAX_NOTE_CHARS = 500
MAX_TEST_TURNS = 3


class InboxError(ValueError):
    """A request the inbox refuses, with a message the person can act on."""


# --- automatic checks -------------------------------------------------------------------------

_WORD = re.compile(r'\w+', re.UNICODE)


def repeating(text: str) -> bool:
    """True when a reply is stuck in a loop: a line or a 4-word phrase keeps coming back.

    Short replies never count, so an honest "No, no, no." is not a failure.
    """
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 12]
    if len(lines) >= 4 and max(lines.count(line) for line in set(lines)) >= 3:
        return True
    words = [w.casefold() for w in _WORD.findall(text)]
    if len(words) < 24:
        return False
    grams = [' '.join(words[i:i + 4]) for i in range(len(words) - 3)]
    return len(set(grams)) / len(grams) < 0.4


def auto_reason(reply: str, finish_reason: str | None) -> str | None:
    if not reply.strip():
        return 'empty'
    if finish_reason == 'length':
        return 'truncated'
    if repeating(reply):
        return 'repeating'
    return None


# --- helpers ----------------------------------------------------------------------------------

def user_turns(messages) -> list[str]:
    return [m['content'] for m in messages if isinstance(m, dict) and m.get('role') == 'user' and isinstance(m.get('content'), str)]


def question_key(turns) -> str:
    """Whitespace- and case-insensitive identity of a conversation's user turns."""
    normal = '\n␞\n'.join(' '.join(t.casefold().split()) for t in turns)
    return hashlib.sha256(normal.encode()).hexdigest()


def expires_at(project):
    from modelanvil.core.privacy import project_policy
    days = project_policy(project.tenant_id, project.pk)['measurement_retention_days']
    return timezone.now() + timedelta(days=max(1, int(days)))


def purge_expired(project) -> int:
    from modelanvil.runners.models import FailureReport
    deleted, _ = FailureReport.all_objects.filter(project=project, expires_at__lte=timezone.now()).delete()
    return deleted


def current(rows):
    """Only failures inside their time limit. An expired one is gone for every reader, also before it is removed."""
    return rows.filter(expires_at__gt=timezone.now())


def shorten_retention(project, days):
    """A shorter period also applies to failures that are already stored; a longer one never brings time back."""
    from modelanvil.runners.models import FailureReport
    limit = F('created_at') + timedelta(days=max(1, int(days)))
    FailureReport.all_objects.filter(project=project, expires_at__gt=limit).update(expires_at=limit)


def _locked(row):
    """The failure, locked for a decision about it."""
    from modelanvil.runners.models import FailureReport
    found = current(FailureReport.all_objects.select_for_update().filter(pk=row.pk)).first()
    if found is None:
        raise InboxError('This failure passed its time limit and is no longer available.')
    _open(found)
    return found


def _trim(project):
    from modelanvil.runners.models import FailureReport
    rows = FailureReport.all_objects.filter(project=project, status='new')
    stale = list(rows.order_by('-created_at', '-pk').values_list('pk', flat=True)[MAX_OPEN:])
    if stale:
        FailureReport.all_objects.filter(pk__in=stale).delete()


def verify(*, tenant, project, request_id, messages, reply, deployment=None) -> bool:
    """True when the reported text matches what ModelAnvil logged for that completion.

    The inference log keeps only digests, so a report can be checked without the log ever holding
    the text. Apps usually send the conversation without the deployment's system prompt, so both
    forms are tried.
    """
    if request_id is None:
        return False
    from modelanvil.runners.models import InferenceRequest
    from modelanvil.runners.training.runtime import digest
    logged = InferenceRequest.all_objects.filter(tenant_id=tenant, project=project, request_id=request_id,
                                                 status='completed').only('input_digest', 'output_digest').first()
    if logged is None:
        return False
    candidates = [messages]
    if deployment is not None and deployment.system_prompt and not any(m['role'] == 'system' for m in messages):
        candidates.append([{'role': 'system', 'content': deployment.system_prompt}, *messages])
    served = hashlib.sha256(reply.encode()).hexdigest() if reply else ''  # the log keeps '' for an empty reply
    return (served == logged.output_digest
            and any(digest(c) == logged.input_digest for c in candidates))


def completion_request_id(value):
    """The request UUID inside an OpenAI-style ``chatcmpl-<hex>`` id, or None."""
    import uuid
    if not isinstance(value, str) or not value:
        return None
    raw = value[len('chatcmpl-'):] if value.startswith('chatcmpl-') else value
    try:
        return uuid.UUID(hex=raw.replace('-', ''))
    except ValueError:
        raise InboxError('completion_id must be the id field of a chat completion, such as chatcmpl-…') from None


# --- intake -----------------------------------------------------------------------------------

def report(*, project, actor, source, messages, reply, reason='wrong', note='', deployment=None, model_version=None,
           completion_id=None):
    """Store one failure. ``messages`` is the conversation up to (not including) the bad reply."""
    from modelanvil.runners.models import FailureReport
    if source not in SOURCES:
        raise InboxError('Source is app, chat or auto.')
    if reason not in REASONS:
        raise InboxError('Reason is one of: ' + ', '.join(REASONS) + '.')
    if not isinstance(reply, str) or len(reply) > MAX_REPLY_CHARS:
        raise InboxError(f'Send the bad reply as text of at most {MAX_REPLY_CHARS:,} characters.')
    if not reply.strip() and reason != 'empty':
        raise InboxError('Send the bad reply, or use reason "empty" for a blank one.')
    if not isinstance(note, str) or len(note) > MAX_NOTE_CHARS:
        raise InboxError(f'Keep the note under {MAX_NOTE_CHARS} characters.')
    if not user_turns(messages):
        raise InboxError('The conversation needs at least one user message.')
    if messages[-1]['role'] != 'user':
        raise InboxError('End the conversation with the user message the model answered.')
    request_id = completion_request_id(completion_id)
    if deployment is not None:
        model_version = deployment.model_version
    verified = verify(tenant=project.tenant_id, project=project, request_id=request_id, messages=messages,
                      reply=reply, deployment=deployment)
    if verified and deployment is not None:
        from modelanvil.runners.models import InferenceRequest
        served = InferenceRequest.all_objects.filter(project=project, request_id=request_id).select_related('model_version__model').first()
        if served is not None and served.model_version is not None:
            model_version = served.model_version  # a canary may have served another version than the live one
    with transaction.atomic():
        if request_id is not None:
            existing = current(FailureReport.all_objects.filter(project=project, request_id=request_id)).first()
            if existing is not None:
                return existing, False
        row = FailureReport.all_objects.create(
            tenant_id=project.tenant_id, project=project, deployment=deployment,
            deployment_name=deployment.name if deployment else '', model_version=model_version,
            model_name=(model_version.model.name if model_version else '')[:180], request_id=request_id, verified=verified,
            source=source, reason=reason, note=note.strip(), messages=messages, reply=reply,
            reported_by=str(actor or ''), expires_at=expires_at(project))
        _trim(project)
    from modelanvil.runners import canary
    canary.report_failure(row)
    return row, True


def catch(request, project, *, record, messages, reply, finish_reason):
    """Flag an obvious failure on a deployment that opted in. Never raises: replies come first."""
    try:
        deployment = getattr(request, 'modelanvil_deployment', None) or getattr(getattr(request, '_request', None), 'modelanvil_deployment', None)
        if deployment is None or not deployment.catch_failures:
            return
        reason = auto_reason(reply, finish_reason)
        if reason is None:
            return
        convo = [m for m in messages if isinstance(m, dict) and isinstance(m.get('content'), str)]
        if not convo or convo[-1].get('role') != 'user' or sum(len(m['content']) for m in convo) > 60_000:
            return
        from modelanvil.runners.models import FailureReport
        if FailureReport.all_objects.filter(project=project, request_id=record.request_id).exists():
            return
        served = record.model_version or deployment.model_version  # a canary may have served another version
        FailureReport.all_objects.create(
            tenant_id=project.tenant_id, project=project, deployment=deployment, deployment_name=deployment.name,
            model_version=served, model_name=served.model.name[:180],
            request_id=record.request_id, verified=True, source='auto', reason=reason,
            messages=[{'role': m['role'], 'content': m['content']} for m in convo], reply=reply[:MAX_REPLY_CHARS],
            reported_by='', expires_at=expires_at(project))
        _trim(project)
    except Exception:  # the inbox is best-effort and must never break a reply
        logger.exception('Failure inbox check failed')


# --- resolution -------------------------------------------------------------------------------

def _test_keys(project) -> dict[str, str]:
    from modelanvil.runners.models import ConversationTestSet
    keys = {}
    for test_set in ConversationTestSet.all_objects.filter(project=project).only('name', 'cases'):
        for case in test_set.cases:
            if isinstance(case, dict) and isinstance(case.get('turns'), list):
                keys.setdefault(question_key(case['turns']), test_set.name)
    return keys


def _training_keys(project) -> set[str]:
    from modelanvil.runners.models import ChatExample
    return {question_key(user_turns(row.messages)) for row in ChatExample.all_objects.filter(project=project).only('messages')}


def test_turns(row) -> list[str]:
    return [t[:2000] for t in user_turns(row.messages)[-MAX_TEST_TURNS:]]


def _open(row):
    if row.status != 'new':
        raise InboxError(f'This failure was already {row.status}.')


def train(row, *, actor, reply, max_examples):
    """Save the corrected reply as a chat training example, for the next version of the model that answered."""
    from modelanvil.builds import corrections, fixes
    from modelanvil.runners.models import ChatExample
    _open(row)
    build = corrections.builds_for([row]).get(row.pk)
    answers = corrections.answers(build, row.reply)
    if not isinstance(reply, str) or not reply.strip():
        raise InboxError('Write the reply the model should have given.')
    if len(reply) > MAX_REPLY_CHARS:
        raise InboxError(f'Keep the corrected reply under {MAX_REPLY_CHARS:,} characters.')
    if answers:
        label = corrections.label_in(reply, answers['labels'])
        if label is None:
            raise InboxError(f'"{reply.strip()[:80]}" is not one of this model\'s labels. Pick one of: {", ".join(answers["labels"])}.')
        if label == answers['given']:
            raise InboxError(f'The model already answered {label}. Pick the label it should have given.')
        reply = label
    if reply.strip() == row.reply.strip():
        raise InboxError('Change the reply first. Training on the bad answer would teach the model to repeat it.')
    tests = _test_keys(row.project)
    name = tests.get(question_key(test_turns(row))) or tests.get(question_key(user_turns(row.messages)))
    if name:
        raise InboxError(f'This question is already a test in "{name}". Training on it would make that test meaningless.')
    if build and (match := corrections.repeats_test(build, user_turns(row.messages))):
        raise InboxError(corrections.refusal(match))
    with transaction.atomic():
        row = _locked(row)
        if ChatExample.all_objects.filter(project=row.project).count() >= max_examples:
            raise InboxError(f'A project keeps at most {max_examples:,} saved examples. Download and remove some first.')
        example = ChatExample.all_objects.create(
            tenant_id=row.tenant_id, project=row.project,
            messages=[*row.messages, {'role': 'assistant', 'content': reply.strip()}],
            model_name=(f'Fix for {row.deployment_name or row.model_name}' if (row.deployment_name or row.model_name) else 'Failure inbox fix')[:180],
            edited=True, created_by=str(actor or ''))
        if build:
            fixes.link(build.model, example, report=row.failure_id)
        row.status, row.outcome, row.resolved_by = 'trained', {'example_id': str(example.example_id)}, str(actor or '')
        row.save(update_fields=['status', 'outcome', 'resolved_by', 'updated_at'])
    return row


def test(row, *, actor, kind='help', test_set=None, new_set_name='', max_cases, max_sets):
    """Add the question to a regression test set, creating one for the deployment when asked."""
    from modelanvil.runners.models import ConversationTestSet
    _open(row)
    if kind not in ('help', 'decline'):
        raise InboxError('Kind is help (it should have answered well) or decline (it should have said no).')
    turns = test_turns(row)
    trained = _training_keys(row.project)
    if question_key(turns) in trained or question_key(user_turns(row.messages)) in trained:
        raise InboxError('This question is already a training example. Testing on it would not show whether the model learned.')
    with transaction.atomic():
        row = _locked(row)
        if test_set is None:
            name = (new_set_name or '').strip()[:80]
            if not name:
                raise InboxError('Pick a test set or name a new one.')
            if ConversationTestSet.all_objects.filter(project=row.project).count() >= max_sets:
                raise InboxError(f'A project keeps at most {max_sets} test sets.')
            if ConversationTestSet.all_objects.filter(project=row.project, name=name).exists():
                raise InboxError('A test set with this name already exists. Pick it from the list instead.')
            job = (row.deployment.system_prompt if row.deployment and row.deployment.system_prompt else '').strip()[:1500] \
                or f'Answer the questions people ask the {row.deployment_name or row.model_name or "app"} assistant, accurately and helpfully.'[:1500]
            test_set = ConversationTestSet.all_objects.create(tenant_id=row.tenant_id, project=row.project, name=name,
                job=job, cases=[], created_by=str(actor or ''))
        else:
            test_set = ConversationTestSet.all_objects.select_for_update().get(pk=test_set.pk)
        if len(test_set.cases) >= max_cases:
            raise InboxError(f'"{test_set.name}" is full ({max_cases} conversations). Pick another set or start a new one.')
        if any(question_key(c.get('turns', [])) == question_key(turns) for c in test_set.cases if isinstance(c, dict)):
            raise InboxError(f'"{test_set.name}" already tests this question.')
        case_id = f'inbox-{row.failure_id.hex[-12:]}'
        label = row.note or dict(LABELS).get(row.reason, row.reason)
        test_set.cases = [*test_set.cases, {'id': case_id, 'kind': kind, 'varied': f'From the failure inbox: {label}'[:200], 'turns': turns}]
        test_set.save(update_fields=['cases', 'updated_at'])
        row.status, row.resolved_by = 'tested', str(actor or '')
        row.outcome = {'test_set_id': str(test_set.set_id), 'test_set_name': test_set.name, 'case_id': case_id}
        row.save(update_fields=['status', 'outcome', 'resolved_by', 'updated_at'])
    return row


def dismiss(row, *, actor):
    _open(row)
    row.status, row.resolved_by = 'dismissed', str(actor or '')
    row.save(update_fields=['status', 'resolved_by', 'updated_at'])
    return row


LABELS = (
    ('wrong', 'Wrong answer'), ('unhelpful', 'Not helpful'), ('unsafe', 'Unsafe'), ('off_topic', 'Off topic'),
    ('format', 'Wrong format'), ('too_long', 'Too long'), ('truncated', 'Cut off'), ('empty', 'Empty reply'),
    ('repeating', 'Repeats itself'), ('other', 'Other'),
)


def summary(project) -> dict:
    """Counts for the inbox header and each deployment."""
    from django.db.models import Count
    from modelanvil.runners.models import FailureReport
    rows = current(FailureReport.all_objects.filter(project=project))
    status = {r['status']: r['n'] for r in rows.values('status').annotate(n=Count('pk'))}
    reasons = {r['reason']: r['n'] for r in rows.filter(status='new').values('reason').annotate(n=Count('pk'))}
    deployments = {}
    for r in rows.values('deployment_name', 'status').annotate(n=Count('pk')):
        entry = deployments.setdefault(r['deployment_name'] or '', {key: 0 for key in STATUSES})
        entry[r['status']] = r['n']
    week = rows.filter(created_at__gte=timezone.now() - timedelta(days=7)).count()
    return {'counts': {key: status.get(key, 0) for key in STATUSES}, 'reasons': reasons,
            'deployments': [{'name': name, 'counts': counts} for name, counts in sorted(deployments.items())],
            'last_7_days': week, 'limit': MAX_OPEN}
