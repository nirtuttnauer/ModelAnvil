"""Who wrote each row of a dataset version, and under which teacher's terms.

A build knows who wrote its rows and says so while it saves them (``declared``). A file somebody uploads cannot say it about
itself: its rows count as uploaded, whatever the file claims. The mark travels on each row (``metadata.row_source``) through
preparation, edits and mixing, so the counts are always counted from the rows that were published. The format is described in
docs/engineering/model-passport.md.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

TEACHER, PERSON, UPLOADED, CORRECTED, NOT_RECORDED = 'teacher', 'person', 'uploaded', 'corrected', 'not_recorded'
#: ``uploaded``: came in a file, and nobody recorded who wrote it. ``corrected``: a person changed the answer of a row that
#: existed; the mark keeps the ``teacher`` that wrote the row first, because the question is still the teacher's.
#: ``not_recorded``: from a dataset version published before this was kept.
KINDS = (TEACHER, PERSON, UPLOADED, CORRECTED, NOT_RECORDED)
VERSION = 1
MARK = 'row_source'
#: On a row a person answered after seeing a model's suggestion. It may be trained on, but it can't be a blind test case.
LED = 'saw_suggestion'

_declared = ContextVar('declared_row_teacher', default=None)


@contextmanager
def declared(*teachers):
    """Believe the ``written_by`` of the rows saved inside. Each teacher describes a model that wrote rows and needs an ``id``;
    a row says which one with ``teacher``, and means the first when it does not."""
    token = _declared.set(teachers)
    try:
        yield
    finally:
        _declared.reset(token)


def of_record(record):
    """The mark for one row of a training file, or nothing when nobody vouches for the file."""
    by = record.get('written_by')
    if _declared.get() is None or by not in KINDS:
        return {}
    teacher = record.get('teacher') or (_declared.get()[0]['id'] if by == TEACHER else None)
    return {MARK: _mark(by, teacher, record.get(LED) is True)}


def _mark(by, teacher, led=False):
    return {'by': by, **({'teacher': teacher} if teacher and by in (TEACHER, CORRECTED) else {}), **({LED: True} if led else {})}


def carried(mark, recorded):
    """What a training file says about a row taken from a dataset version. ``mark`` is the row's own, or nothing;
    ``recorded`` is whether that version records who wrote its rows."""
    by = (mark or {}).get('by')
    if by not in KINDS:
        return {'written_by': UPLOADED if recorded else NOT_RECORDED}
    return {'written_by': by, **{key: value for key, value in _mark(by, mark.get('teacher'), mark.get(LED) is True).items() if key != 'by'}}


def settle(rows):
    """Drop marks that a file brought along itself."""
    if _declared.get() is None:
        for row in rows:
            if isinstance(row.get('metadata'), dict):
                row['metadata'].pop(MARK, None)


def corrected(row):
    """Mark a row whose answer a person changed. A teacher that wrote it stays on the record, with its terms."""
    metadata = row.get('metadata') or {}
    row['metadata'] = {**metadata, MARK: _mark(CORRECTED, (metadata.get(MARK) or {}).get('teacher'), (metadata.get(MARK) or {}).get(LED) is True)}


def summary(rows, teachers=(), unmarked=lambda row: UPLOADED):
    """What a dataset version records: how many rows each kind of writer has, and each teacher with its terms,
    the ``rows`` it wrote and how many more of its rows a person ``corrected``."""
    counts, written = dict.fromkeys(KINDS, 0), {}
    for row in rows:
        mark = (row.get('metadata') or {}).get(MARK) or {}
        by = mark.get('by') if mark.get('by') in KINDS else unmarked(row)
        counts[by] += 1
        if by == TEACHER or (by == CORRECTED and mark.get('teacher')):
            written.setdefault(mark.get('teacher'), {'rows': 0, 'corrected': 0})['rows' if by == TEACHER else 'corrected'] += 1
    known = {teacher['id']: teacher for teacher in teachers}
    return {'version': VERSION, 'rows': counts,
            'teachers': [{**known.get(key, {'id': key}), **count} for key, count in sorted(written.items(), key=lambda item: (-sum(item[1].values()), str(item[0])))]}


def published(prepared):
    """The summary for rows being published now."""
    return summary(prepared['rows'], _declared.get() or ())


def inherited(prepared, parents, parent_of):
    """The summary for rows taken from other dataset versions. ``parent_of(row)`` gives the id of the version a row came from."""
    recorded = {str(parent.revision_id): (parent.metadata or {}).get('row_sources') for parent in parents}
    teachers = {teacher['id']: teacher for found in recorded.values() if found for teacher in found['teachers']}
    return summary(prepared['rows'], teachers.values(), lambda row: UPLOADED if recorded.get(parent_of(row)) else NOT_RECORDED)
