"""Exports from other labeling tools become prompt/response training records.

People leaving Label Studio or Argilla can upload the export file as it is. Only
human labels are used: model predictions and Argilla suggestions are drafts, not
labels, so tasks that have nothing else are left out. When several people labeled
the same task, a ground-truth annotation wins, then a strict majority; a tie is
left out rather than guessed. The summary says how many tasks were left out and why.

Supported files:

- Label Studio JSON export: a list of tasks with ``data`` and ``annotations``
  (``completions`` in old versions). Choices, taxonomy, text area, rating, number
  and span labels become the reply.
- Argilla 2.x ``records.to_list()`` / ``to_dict(orient='index')`` values: ``fields`` and ``responses``.
- Argilla 2.x flattened records or Hub datasets: ``<question>.responses`` with
  ``.users`` and ``.status`` columns.
- Argilla 1.x ``FeedbackDataset`` on the Hub: a question column holding a list of
  ``{user_id, value, status}`` responses.
"""
from collections import Counter

LABEL_STUDIO = 'label_studio'
ARGILLA = 'argilla'
NAMES = {LABEL_STUDIO: 'Label Studio', ARGILLA: 'Argilla'}
MAX_TASKS = 20000
_LABEL_STUDIO_TYPES = ('choices', 'taxonomy', 'textarea', 'labels', 'rating', 'number')
# Argilla 2.x ``to_dict()`` leaves status out of responses and flattening writes None when it is unset;
# drafts and discarded responses are named and left out.
_SUBMITTED = (None, 'submitted')


class ExportError(ValueError):
    pass


def detect(records):
    """Return the tool whose export these parsed records are, or None for ordinary training data."""
    sample = [record for record in records[:20] if isinstance(record, dict)]
    if not sample or len(sample) != min(len(records), 20):
        return None
    if all(isinstance(r.get('data'), dict) and isinstance(r.get('annotations', r.get('completions')), list) for r in sample):
        return LABEL_STUDIO
    if all(isinstance(r.get('fields'), dict) and isinstance(r.get('responses'), dict) for r in sample):
        return ARGILLA
    if all(_flat_questions(r) or _v1_questions(r) for r in sample):
        return ARGILLA
    return None


def convert(records, tool):
    """Return (prompt/response records, summary). Raises ExportError when nothing usable remains."""
    if len(records) > MAX_TASKS:
        raise ExportError(f'The {NAMES[tool]} export has more than {MAX_TASKS:,} tasks. Export a smaller view or split it.')
    tasks = [_label_studio_task(record) if tool == LABEL_STUDIO else _argilla_record(record) for record in records]
    # One question becomes the reply: the one most tasks answer. Ties go to the first seen.
    seen = Counter()
    order = {}
    for _text, answers in tasks:
        for question in answers:
            seen[question] += 1
            order.setdefault(question, len(order))
    if not seen:
        raise ExportError(f'No task in this {NAMES[tool]} export has a human label. Predictions and suggestions are not used as labels; '
                          'label some tasks, export again and upload the new file.')
    question = max(seen, key=lambda name: (seen[name], -order[name]))
    converted, unlabeled, disagreed, no_text = [], 0, 0, 0
    for number, (text, answers) in enumerate(tasks, 1):
        votes = answers.get(question)
        if not votes:
            unlabeled += 1
            continue
        reply = _decide(votes)
        if reply is None:
            disagreed += 1
            continue
        if not text:
            no_text += 1
            continue
        converted.append({'prompt': text, 'response': reply, 'source_task': number})
    if not converted:
        raise ExportError(f'No task in this {NAMES[tool]} export has both text and an agreed human label for "{question}".')
    noun = 'task' if tool == LABEL_STUDIO else 'record'
    parts = [f'Imported {len(converted)} of {_count(len(tasks), noun)} from {NAMES[tool]}, using the labels for "{question}".']
    if unlabeled:
        parts.append(f'Left out {_count(unlabeled, noun)} with no human label for it.')
    if disagreed:
        parts.append(f'Left out {_count(disagreed, noun)} where the people who labeled {"it" if disagreed == 1 else "them"} disagreed.')
    if no_text:
        parts.append(f'Left out {_count(no_text, noun)} with no text to learn from.')
    others = sorted((name for name in seen if name != question), key=lambda name: order[name])
    if others:
        parts.append('Other questions in the file were not used: ' + ', '.join(f'"{name}"' for name in others[:5]) + '.')
    summary = {'tool': tool, 'tool_name': NAMES[tool], 'question': question, 'tasks': len(tasks), 'imported': len(converted),
               'left_out_unlabeled': unlabeled, 'left_out_disagreement': disagreed, 'left_out_no_text': no_text,
               'other_questions': others, 'message': ' '.join(parts)}
    return converted, summary


def _count(number, noun):
    return f'{number} {noun}' + ('' if number == 1 else 's')


def _decide(votes):
    """votes: [(answer, is_ground_truth)]. Ground truth wins, then a strict majority."""
    truth = {answer for answer, ground in votes if ground}
    if len(truth) == 1:
        return truth.pop()
    if truth:
        return None
    counts = Counter(answer for answer, _ground in votes).most_common()
    answer, count = counts[0]
    return answer if count * 2 > len(votes) else None


def _text(value):
    return value.strip() if isinstance(value, str) else ''


def _input_text(fields, preferred=()):
    strings = {key: _text(value) for key, value in fields.items() if _text(value)}
    for key in (*preferred, 'text'):
        if key in strings:
            return strings[key]
    # URLs point at media a text model cannot read.
    strings = {key: value for key, value in strings.items() if not value.startswith(('http://', 'https://', 's3://', 'gs://', '/data/'))}
    if len(strings) == 1:
        return next(iter(strings.values()))
    return '\n\n'.join(f'{key}:\n{value}' for key, value in strings.items())


def _answer(value):
    """A label value as reply text: lists are joined, numbers kept, empty values dropped."""
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, (int, float)):
        return str(int(value)) if float(value).is_integer() else str(value)
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [_answer(item) for item in value]
        return ', '.join(part for part in parts if part)
    return ''


# Label Studio ---------------------------------------------------------------

def _label_studio_task(task):
    data = task.get('data') if isinstance(task, dict) else None
    annotations = task.get('annotations', task.get('completions')) if isinstance(task, dict) else None
    if not isinstance(data, dict) or not isinstance(annotations, list):
        raise ExportError('Every Label Studio task needs "data" and "annotations". Export again as JSON, not JSON-MIN or CSV.')
    answers, targets = {}, []
    for annotation in annotations:
        if not isinstance(annotation, dict) or annotation.get('was_cancelled') or not isinstance(annotation.get('result'), list):
            continue
        ground = annotation.get('ground_truth') is True
        for control, answer, target in _label_studio_results(annotation['result']):
            answers.setdefault(control, []).append((answer, ground))
            if target:
                targets.append(target)
    return _input_text(data, targets), answers


def _label_studio_results(results):
    """Yield (control name, reply text, input name) for each labeled control in one annotation."""
    grouped = {}
    for result in results:
        if not isinstance(result, dict) or result.get('type') not in _LABEL_STUDIO_TYPES or not isinstance(result.get('value'), dict):
            continue
        control = result.get('from_name') if isinstance(result.get('from_name'), str) else result['type']
        grouped.setdefault(control, []).append(result)
    for control, items in grouped.items():
        kind = items[0]['type']
        target = items[0].get('to_name') if isinstance(items[0].get('to_name'), str) else ''
        if kind == 'labels':
            spans = []
            for item in items:
                value = item['value']
                label = _answer(value.get('labels'))
                if label and _text(value.get('text')):
                    spans.append((value.get('start') if isinstance(value.get('start'), int) else 0, f'{value["text"].strip()}: {label}'))
            answer = '\n'.join(line for _start, line in sorted(spans))
        elif kind == 'taxonomy':
            paths = [' / '.join(_answer(part) for part in path) if isinstance(path, list) else _answer(path)
                     for item in items for path in item['value'].get('taxonomy') or []]
            answer = ', '.join(path for path in paths if path)
        elif kind == 'textarea':
            answer = '\n'.join(_answer(item['value'].get('text')) for item in items).strip()
        else:
            answer = _answer(items[0]['value'].get(kind))
        if answer:
            yield control, answer, target


# Argilla --------------------------------------------------------------------

def _flat_questions(record):
    # Unlabeled records can hold null where labeled ones hold a list.
    return [key[:-len('.responses')] for key, value in record.items()
            if key.endswith('.responses') and (value is None or isinstance(value, list))] if isinstance(record, dict) else []


def _v1_questions(record):
    """Argilla 1.x Hub columns: a list of responses, next to the question's "-suggestion" column."""
    if not isinstance(record, dict):
        return []
    return [key for key, value in record.items() if isinstance(value, list) and (value or f'{key}-suggestion' in record)
            and all(isinstance(item, dict) and 'value' in item and 'status' in item and 'user_id' in item for item in value)]


def _argilla_record(record):
    if not isinstance(record, dict):
        raise ExportError('Every Argilla record must be an object.')
    answers = {}
    if isinstance(record.get('fields'), dict):
        fields = record['fields']
        for question, responses in (record.get('responses') or {}).items():
            if isinstance(responses, list):
                answers[question] = [(_answer(r.get('value')), False) for r in responses
                                     if isinstance(r, dict) and r.get('status') in _SUBMITTED and _answer(r.get('value'))]
        return _input_text(fields), {q: votes for q, votes in answers.items() if votes}
    flat = _flat_questions(record)
    if flat:
        used = set()
        for question in flat:
            values = record[f'{question}.responses'] or []
            statuses = record.get(f'{question}.responses.status')
            statuses = statuses if isinstance(statuses, list) and len(statuses) == len(values) else ['submitted'] * len(values)
            answers[question] = [(_answer(value), False) for value, status in zip(values, statuses, strict=False)
                                 if status in _SUBMITTED and _answer(value)]
            used |= {key for key in record if key == question or key.startswith(question + '.')}
    else:
        used = set()
        for question in _v1_questions(record):
            answers[question] = [(_answer(r['value']), False) for r in record[question]
                                 if r.get('status') == 'submitted' and _answer(r['value'])]
            used |= {key for key in record if key == question or key.startswith(question + '-')}
    skip = used | {'id', 'status', '_server_id', 'external_id', 'metadata', 'inserted_at', 'updated_at', 'vectors'}
    fields = {key: value for key, value in record.items() if key not in skip and '.' not in key}
    return _input_text(fields), {q: votes for q, votes in answers.items() if votes}
