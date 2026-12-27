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
#: ``uploaded``: came in a file, and nobody recorded who wrote it. ``corrected``: a person changed a row that existed.
#: ``not_recorded``: from a dataset version published before this was kept.
KINDS = (TEACHER, PERSON, UPLOADED, CORRECTED, NOT_RECORDED)
VERSION = 1
MARK = 'row_source'

_declared = ContextVar('declared_row_teacher', default=None)


@contextmanager
def declared(teacher):
    """Believe the ``written_by`` of the rows saved inside. ``teacher`` describes the model that wrote the teacher's rows; it needs an ``id``."""
    token = _declared.set(teacher)
    try:
        yield
    finally:
        _declared.reset(token)


def of_record(record):
    """The mark for one row of a training file, or nothing when nobody vouches for the file."""
    by = record.get('written_by')
    if _declared.get() is None or by not in (TEACHER, PERSON, CORRECTED):
        return {}
    return {MARK: {'by': by, **({'teacher': _declared.get()['id']} if by == TEACHER else {})}}


def settle(rows):
    """Drop marks that a file brought along itself."""
    if _declared.get() is None:
        for row in rows:
            if isinstance(row.get('metadata'), dict):
                row['metadata'].pop(MARK, None)


def corrected(row):
    """Mark a row whose answer a person changed."""
    row['metadata'] = {**(row.get('metadata') or {}), MARK: {'by': CORRECTED}}


def summary(rows, teachers=(), unmarked=lambda row: UPLOADED):
    """What a dataset version records: how many rows each kind of writer has, and each teacher with its terms."""
    counts, written = dict.fromkeys(KINDS, 0), {}
    for row in rows:
        mark = (row.get('metadata') or {}).get(MARK) or {}
        by = mark.get('by') if mark.get('by') in KINDS else unmarked(row)
        counts[by] += 1
        if by == TEACHER:
            written[mark.get('teacher')] = written.get(mark.get('teacher'), 0) + 1
    known = {teacher['id']: teacher for teacher in teachers}
    return {'version': VERSION, 'rows': counts,
            'teachers': [{**known.get(key, {'id': key}), 'rows': count} for key, count in sorted(written.items(), key=lambda item: (-item[1], str(item[0])))]}


def published(prepared):
    """The summary for rows being published now."""
    teacher = _declared.get()
    return summary(prepared['rows'], [teacher] if teacher else [])


def inherited(prepared, parents, parent_of):
    """The summary for rows taken from other dataset versions. ``parent_of(row)`` gives the id of the version a row came from."""
    recorded = {str(parent.revision_id): (parent.metadata or {}).get('row_sources') for parent in parents}
    teachers = {teacher['id']: teacher for found in recorded.values() if found for teacher in found['teachers']}
    return summary(prepared['rows'], teachers.values(), lambda row: UPLOADED if recorded.get(parent_of(row)) else NOT_RECORDED)
