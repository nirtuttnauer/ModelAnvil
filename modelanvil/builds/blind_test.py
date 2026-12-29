"""The blind test of a build belongs to the person: every case can be checked, corrected, removed or added to
until the test is approved.

A case is ``{id, input, expected, target, author}``. IDs are ``c1``, ``c2``... and never reused inside a build. A case a
person changed also keeps ``original`` (its first text, answer and author) and ``changed`` (who and when); a case someone
looked at has ``checked``. Removed cases move to ``build.removed_cases`` so they can be put back.
"""
from __future__ import annotations

import json

from django.utils import timezone

from modelanvil.data.copies import Copies, same_words

MAX_TEXT = 2000
MAX_CASES = 200


class CaseError(ValueError):
    pass


def _number(case):
    return int(case['id'][1:])


def numbered(cases):
    """The cases with an ID each. Builds saved before cases had IDs get them from their order, so every read agrees."""
    return [case if case.get('id') else {**case, 'id': f'c{position}'} for position, case in enumerate(cases, start=1)]


def stamp(actor):
    return {'by': actor, 'at': timezone.now().isoformat()}


def _text(value, what):
    if not isinstance(value, str) or not value.strip():
        raise CaseError(f'Write the {what}.')
    if len(value) > MAX_TEXT:
        raise CaseError(f'Keep the {what} under {MAX_TEXT:,} characters.')
    return value.strip()


def _answer(value, spec):
    """The expected answer as the scorer needs it: one of the labels, a JSON object, or text."""
    value = _text(value, 'expected answer')
    if spec['task'] in ('classification', 'guardrail'):
        label = next((label for label in spec['labels'] if label.casefold() == value.casefold()), None)
        if label is None:
            raise CaseError(f'"{value[:80]}" is not one of this model\'s labels: {", ".join(spec["labels"])}.')
        return label
    if spec['metric'] == 'json_match':
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = None
        if not isinstance(parsed, dict):
            raise CaseError('Write the expected answer as a JSON object, such as {"date": "2026-01-31"}.')
    return value


def _refuse_copies(message, cases, examples):
    """A blind case may not repeat what training saw, in the same or nearly the same words, nor another case."""
    known = Copies([message, *(e['input'] for e in examples), *(case['input'] for case in cases)])
    # Examples written while the test waits get their split at the end of writing; until then every kept one is for training.
    seen = next((e for e in examples if e.get('split', 'train' if e.get('status') == 'verified' else '') == 'train' and known.repeats(message, e['input'])), None)
    if seen:
        raise CaseError('This message copies a training example, and a test only counts when training never saw it: '
                        f'"{seen["input"][:200]}" Write about a different situation.')
    twin = next((case for case in cases if same_words(message, case['input'])), None)
    if twin:
        raise CaseError(f'This message is already in the test, as case {_number(twin)}.')


def _target(expected, case, spec):
    return expected if spec['task'] in ('classification', 'guardrail') else (case or {}).get('target') or 'help'


def add(build, message, expected, actor):
    """Add a person's own case. Returns it."""
    cases, removed = numbered(build.test_cases), build.removed_cases
    if len(cases) >= MAX_CASES:
        raise CaseError(f'A blind test holds at most {MAX_CASES} cases.')
    message, expected = _text(message, 'message'), _answer(expected, build.spec)
    _refuse_copies(message, cases, build.examples)
    number = 1 + max((_number(case) for case in (*cases, *removed)), default=0)
    case = {'id': f'c{number}', 'input': message, 'expected': expected, 'target': _target(expected, None, build.spec),
            'author': 'person', 'added': stamp(actor), 'checked': stamp(actor)}
    build.test_cases = [*cases, case]
    return case


def edit(build, case_id, actor, *, message=None, expected=None, checked=None):
    """Correct a case's message or expected answer, or mark it as checked. Returns the case."""
    cases = numbered(build.test_cases)
    position = next((i for i, case in enumerate(cases) if case['id'] == case_id), None)
    if position is None:
        raise CaseError('This case is no longer in the test.')
    before = cases[position]
    case = dict(before)
    if message is not None:
        case['input'] = _text(message, 'message')
        if case['input'] != before['input']:
            _refuse_copies(case['input'], [*cases[:position], *cases[position + 1:]], build.examples)
    if expected is not None:
        case['expected'] = _answer(expected, build.spec)
        case['target'] = _target(case['expected'], before, build.spec)
    if (case['input'], case['expected']) != (before['input'], before['expected']):
        original = before.get('original') or {key: before.get(key) for key in ('input', 'expected', 'target', 'author')}
        if (case['input'], case['expected']) == (original['input'], original['expected']):
            case.update(original)  # changed back: it is the first author's case again
            case.pop('original', None)
            case.pop('changed', None)
        else:
            case.update(author='person', original=original, changed=stamp(actor))
        checked = True
    if checked:
        case['checked'] = stamp(actor)
    elif checked is False:
        case.pop('checked', None)
    cases[position] = case
    build.test_cases = cases
    return case


def remove(build, case_id, actor):
    cases = numbered(build.test_cases)
    case = next((case for case in cases if case['id'] == case_id), None)
    if case is None:
        raise CaseError('This case is no longer in the test.')
    build.test_cases = [other for other in cases if other is not case]
    build.removed_cases = [*build.removed_cases, {**case, 'removed': stamp(actor)}]
    return case


def put_back(build, case_id):
    removed = next((case for case in build.removed_cases if case['id'] == case_id), None)
    if removed is None:
        raise CaseError('This case was not removed.')
    cases = numbered(build.test_cases)
    if len(cases) >= MAX_CASES:
        raise CaseError(f'A blind test holds at most {MAX_CASES} cases.')
    _refuse_copies(removed['input'], cases, build.examples)
    case = {key: value for key, value in removed.items() if key != 'removed'}
    build.removed_cases = [other for other in build.removed_cases if other is not removed]
    build.test_cases = sorted([*cases, case], key=_number)
    return case
