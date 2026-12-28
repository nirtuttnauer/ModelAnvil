"""The next version of a model: the rows its last version learned from, plus the corrections a person chose for it.

``combine`` decides what the next version trains on. It reads and writes nothing, so the same rows, corrections and
choices always give the same answer, and the preview shows exactly what the build then does.
"""
from __future__ import annotations

from modelanvil.builds import own_data
from modelanvil.builds.teacher import is_copy, same_words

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
        reason = ('conversation' if fix['turns'] > 1 else 'repeats_test' if any(is_copy(fix['input'], case) for case in tested)
                  else '' if fits(item) else 'too_long')
        if reason:
            left_out.append({**item, 'reason': reason})
            continue
        near = [row for row in kept if is_copy(row['input'], fix['input'])]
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
