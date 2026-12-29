"""Build from the person's own rows: read them, work out the job and labels, check them and split them.

Pure functions over the rows of a published dataset version: no database, model or network, so the same rows and
seed always give the same answer. The person's rows make the blind test first. A teacher only fills labels that
are left with too few rows to learn from, and is never shown a row.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter

from modelanvil.builds.teacher import NEAR_COPY, overlap, same_words, words_in
from modelanvil.core.decision_report import DECISIVE_CASES
from modelanvil.data import row_sources
from modelanvil.data.dataset_health import DOMINANT_LABEL_SHARE, RARE_LABEL_COUNT
from modelanvil.data.detection import privacy_flags
from modelanvil.runners.model_spec import MAX_LABELS, TEST_COUNTS, message_room

SEED = '0'
MAX_LABEL_LENGTH = 40  # the longest label a spec can hold
TRAIN_MINIMUM = 8  # training rows a label (or a job without labels) needs before the teacher stops filling
LEAST_ROWS = 8  # usable rows below which there is nothing to build from
SHOWN = 5  # rows and examples each check lists
SNIPPET = 160
SORTING = ('classification', 'guardrail')
YES_NO = tuple(frozenset(pair) for pair in (
    ('yes', 'no'), ('true', 'false'), ('allowed', 'violation'), ('allow', 'block'), ('safe', 'unsafe'), ('pass', 'fail'),
    ('כן', 'לא'), ('sí', 'no'), ('si', 'no'), ('ja', 'nein'), ('oui', 'non')))
# Why a row is left out of a build, in the order the reasons are checked.
REASONS = ('no_answer', 'conversation', 'unknown_label', 'too_long', 'contradiction', 'copy', 'repeats_test', 'reserved', 'removed_before')


# ---------------------------------------------------------------------------
# Rows and labels
# ---------------------------------------------------------------------------

def clean(text):
    """The text as compared and trained on: one Unicode form, no spaces around it."""
    return unicodedata.normalize('NFC', text or '').strip()


def label_key(label):
    """Equal for labels that differ only in capitals or spacing ("Tech support", "tech-support"). Accents still count."""
    text = ''.join(ch for ch in clean(label) if unicodedata.category(ch) != 'Cf')  # direction marks are invisible
    return re.sub(r'(?<=\w)[\s_-]+(?=\w)', '', unicodedata.normalize('NFC', text.casefold()))


def rows_of(prepared):
    """The rows of a prepared dataset version as ``{'row', 'id', 'input', 'answer', 'group', 'reserved', 'conversation', 'mark'}``.

    ``row`` is the number in the person's file when it is known. ``reserved`` rows are in the version's own test split,
    so they may be tested on but never trained on. ``mark`` says who wrote the row, when that is recorded."""
    reserved = set((prepared.get('split_manifest') or {}).get('test') or [])
    numbers = [re.fullmatch(r'example/(\d+)', (row.get('provenance') or {}).get('source_record_key') or '') for row in prepared['rows']]
    numbers = [int(match.group(1)) if match else None for match in numbers]
    if None in numbers or len(set(numbers)) != len(numbers):
        numbers = range(1, len(prepared['rows']) + 1)
    rows = []
    for number, row in zip(numbers, prepared['rows'], strict=True):
        blocks = [b for b in row.get('blocks') or [] if b.get('type') == 'text']
        asked = [clean(b.get('text')) for b in blocks if b.get('role') == 'user']
        answers = [clean(b.get('text')) for b in blocks if b.get('role') == 'assistant']
        rows.append({'row': number, 'id': row['sample_id'], 'input': asked[-1] if asked else clean(blocks[0].get('text')) if blocks else '',
                     'answer': answers[-1] if answers else '', 'group': row.get('source_group_id') or row['sample_id'],
                     'reserved': row['sample_id'] in reserved, 'conversation': len(asked) > 1 or len(answers) > 1,
                     'mark': (row.get('metadata') or {}).get(row_sources.MARK)})
    return rows


def label_table(rows):
    """``{'labels': [{'label', 'count', 'rare'}], 'merges': [{'into', 'labels', 'rows'}]}`` for the answers in these rows.

    A merge is only a suggestion: labels that differ just in capitals or spacing, into the most common spelling."""
    counts = Counter(row['answer'] for row in rows if row['answer'])
    spellings = {}
    for label, _ in counts.most_common():
        spellings.setdefault(label_key(label), []).append(label)
    merges = [{'into': names[0], 'labels': names[1:], 'rows': sum(counts[name] for name in names[1:])}
              for names in spellings.values() if len(names) > 1]
    return {'labels': [{'label': label, 'count': count, 'rare': count < RARE_LABEL_COUNT} for label, count in counts.most_common()], 'merges': merges}


def _json_keys(answers):
    """The keys most of these JSON objects share, or None when an answer is not a JSON object."""
    keys = Counter()
    for answer in answers:
        try:
            value = json.loads(answer)
        except (ValueError, RecursionError):
            return None
        if not isinstance(value, dict) or not value:
            return None
        keys.update(value.keys())
    return [key for key, count in keys.items() if 2 * count > len(answers)]


def suggest_job(rows):
    """``{'task', 'labels', 'reason'}`` worked out from the answers. ``task`` is None when they do not say, so the person is asked."""
    answers = [row['answer'] for row in rows if row['answer']]
    unclear = {'task': None, 'labels': []}
    if len(answers) < 4:
        return {**unclear, 'reason': 'There are too few answers to tell which job this is. Choose one.'}
    if any(answer.startswith('{') for answer in answers):
        keys = _json_keys(answers)
        if keys:
            return {'task': 'extraction', 'labels': keys, 'reason': 'Every answer is a JSON object with the same fields.'}
        return {**unclear, 'reason': 'Some answers are JSON objects and others are not, or their fields differ. Choose the job.'}
    names = {}
    for item in label_table(rows)['labels']:
        names.setdefault(label_key(item['label']), []).append(item['label'])
    labels = [label for group in names.values() for label in group]
    short = all(len(answer) <= 1.5 * MAX_LABEL_LENGTH and len(answer.split()) <= 6 for answer in answers)
    if len(names) == 1:
        return {**unclear, 'reason': 'Every answer is the same, so there is nothing to tell apart. Choose the job, or add other answers.'}
    if short and 3 * len(names) <= max(6, len(answers)):
        if frozenset(names) in YES_NO:
            return {'task': 'guardrail', 'labels': labels, 'reason': f'Every answer is {" or ".join(labels[:2])}.'}
        return {'task': 'classification', 'labels': labels, 'reason': f'The answers repeat {len(names)} short labels.'}
    words = sorted(len(answer.split()) for answer in answers)
    if len(set(answers)) >= 0.8 * len(answers) and words[len(words) // 2] >= 4:
        return {'task': 'chat', 'labels': [], 'reason': 'The answers are written replies, nearly all different.'}
    return {**unclear, 'reason': 'The answers are neither a few repeated labels, JSON objects nor written replies. Choose the job.'}


# ---------------------------------------------------------------------------
# Length
# ---------------------------------------------------------------------------

def estimated_room(language, text, limit):
    """About how many characters of this text fit in one training example (docs/engineering/language-evidence.md)."""
    letters = [ch for ch in text if ch.isalpha()]
    if letters and 5 * sum(ord(ch) > 0x24F for ch in letters) > len(letters):
        return message_room('Hebrew', limit)
    accented = any(ord(ch) > 0x7F for ch in letters)
    return min(message_room(language, limit) or message_room('English', limit), message_room('Spanish' if accented else 'English', limit))


def length_check(tokenizer, language, limit=128):
    """``(fits(row), measured)``. With the training model's tokenizer the count is exact; without it, characters estimate it.

    ``limit`` is the longest training example on this computer (``managed.guided_limit``)."""
    if tokenizer is None:
        return (lambda row: len(row['input']) + len(row['answer']) <= estimated_room(language, row['input'], limit)), False
    from modelanvil.data.training_import import tokenize_blocks

    def fits(row):
        blocks = [{'type': 'text', 'role': 'user', 'text': row['input']}, {'type': 'text', 'role': 'assistant', 'text': row['answer']}]
        return len(tokenize_blocks(blocks, tokenizer)[1]) <= limit
    return fits, True


# ---------------------------------------------------------------------------
# Which rows a build uses, and how they are split
# ---------------------------------------------------------------------------

def _message_key(text):
    return ' '.join(re.findall(r'\w+', text.lower())) or text


def contradictions(rows):
    """Groups of rows with the same message and different answers. A different spelling of one label is not a contradiction."""
    by_message = {}
    for row in rows:
        by_message.setdefault(_message_key(row['input']), []).append(row)
    return [group for group in by_message.values() if len({label_key(row['answer']) for row in group}) > 1]


def without_copies(rows):
    """``(kept, copies)``: the first of each set of near-copies stays, and rows of the version's own test split go first.

    No two kept rows are near-copies, so whatever the split, a copy never sits on both sides."""
    kept, copies, exact = [], [], {}
    words = {row['row']: words_in(row['input']) for row in rows}
    common = Counter(word for found in words.values() for word in found)
    # Two messages this alike must share one of their few rarest words, so only rows listed under those are compared.
    by_rare_word = {}
    for row in sorted(rows, key=lambda item: not item['reserved']):
        mine, key = words[row['row']], _message_key(row['input'])
        rare = sorted(mine, key=lambda word: (common[word], word))[:len(mine) - math.ceil(NEAR_COPY * len(mine)) + 1]
        twin = exact.get(key)
        if twin is None:
            near = {other['row']: other for word in rare for other in by_rare_word.get(word, ())}
            twin = next((near[number] for number in sorted(near) if overlap(mine, words[number]) >= NEAR_COPY), None)
        if twin is not None:
            copies.append({**row, 'copy_of': twin['row']})
            continue
        exact[key] = row
        kept.append(row)
        for word in rare:
            by_rare_word.setdefault(word, []).append(row)
    return sorted(kept, key=lambda item: item['row']), sorted(copies, key=lambda item: item['row'])


def usable(rows, spec, fits):
    """``(kept, dropped)``: the rows a build can use, and the others by reason. Every row is in exactly one place."""
    sorting = spec['task'] in SORTING
    labels, dropped, kept = set(map(clean, spec['labels'])), {}, []
    for row in rows:
        reason = ('no_answer' if not row['answer'] or not row['input'] else 'conversation' if row['conversation']
                  else 'unknown_label' if sorting and labels and row['answer'] not in labels else '' if fits(row) else 'too_long')
        dropped.setdefault(reason, []).append(row) if reason else kept.append(row)
    if spec['task'] != 'chat':  # two different replies to one question can both be good
        clashing = {row['row'] for group in contradictions(kept) for row in group}
        if clashing:
            dropped['contradiction'] = [row for row in kept if row['row'] in clashing]
            kept = [row for row in kept if row['row'] not in clashing]
    kept, copies = without_copies(kept)
    if copies:
        dropped['copy'] = copies
    return kept, dropped


def quota_for(counts, wanted):
    """How many test cases each label gives: its share of the rows, at least one, and never more than half its rows."""
    room = {label: count // 2 for label, count in counts.items()}
    total, wanted = sum(counts.values()), min(wanted, sum(room.values()))
    share = {label: wanted * count / total for label, count in counts.items()} if total else {}
    quota = {label: min(room[label], max(1, int(share[label]))) for label in counts}
    while sum(quota.values()) < wanted:
        quota[max((label for label in quota if quota[label] < room[label]), key=lambda label: share[label] - quota[label])] += 1
    while sum(quota.values()) > wanted:
        quota[max(quota, key=lambda label: (quota[label] - share[label] if quota[label] > 1 else -1, quota[label]))] -= 1
    return quota


def split_rows(rows, wanted=DECISIVE_CASES, seed=SEED, by_label=True):
    """``(train, test, unused)``. Rows of one group stay together, every label with two rows or more is tested, and no
    label gives more than half its rows to the test. ``unused`` are rows of the version's own test split beyond the largest test."""
    def label(row):
        return row['answer'] if by_label else ''
    counts = Counter(map(label, rows))
    quota = quota_for(counts, wanted)
    groups = {}
    for row in rows:
        groups.setdefault(row['group'], []).append(row)
    order = sorted(groups, key=lambda group: hashlib.sha256(f'{seed}:{group}'.encode()).hexdigest())
    tested, spare, taken = [], [], Counter()

    def take(group):
        tested.append(group)
        taken.update(map(label, groups[group]))

    for group in order:
        if any(row['reserved'] for row in groups[group]):
            take(group) if taken.total() < TEST_COUNTS[-1] else spare.append(group)

    def fill(candidates, limit, most):
        for group in candidates:
            if taken.total() >= wanted:
                return
            size = Counter(map(label, groups[group]))
            if group not in tested and group not in spare and taken.total() + size.total() <= most and all(
                    taken[name] + n <= limit[name] for name, n in size.items()):
                take(group)
    half = {name: count // 2 for name, count in counts.items()}
    fill(order, quota, wanted)
    fill(order, half, wanted)
    fill(sorted(order, key=lambda group: len(groups[group])), half, len(rows))  # only large groups are left: go a little over
    sides = {**dict.fromkeys(tested, 'test'), **dict.fromkeys(spare, 'unused')}
    parts = {'train': [], 'test': [], 'unused': []}
    for row in rows:
        parts[sides.get(row['group'], 'train')].append(row)
    return parts['train'], parts['test'], parts['unused']


def repeating(rows, cases):
    """The numbers of the rows that ask the same as one of these test messages, or nearly the same."""
    words = [words_in(case) for case in cases]
    found = set()
    for row in rows:
        mine = words_in(row['input'])
        if any(same_words(row['input'], case) for case in cases) or any(overlap(mine, other) >= NEAR_COPY for other in words):
            found.add(row['row'])
    return found


def beside_test(rows, asked):
    """``(train, repeats, unused)`` for a build scored on a test it already has: every row is for training, except those
    the test asks and those of the version's own test split. The rest of such a row's group stays out with it."""
    repeats, parts = repeating(rows, asked), ([], [], [])
    tested = {row['group'] for row in rows if row['row'] in repeats}
    reserved = {row['group'] for row in rows if row['reserved']}
    for row in rows:
        parts[1 if row['group'] in tested else 2 if row['group'] in reserved else 0].append(row)
    return parts


def missing_rows(train, spec):
    """How many training rows the teacher should write for each target that is short: ``{}`` when none are."""
    if spec['task'] in SORTING:
        counts = Counter(row['answer'] for row in train)
        return {label: TRAIN_MINIMUM - counts[label] for label in spec['labels'] if counts[label] < TRAIN_MINIMUM}
    return {'help': TRAIN_MINIMUM - len(train)} if len(train) < TRAIN_MINIMUM else {}


def examine(prepared, spec, tokenizer=None, seed=SEED, asked=None, limit=128):
    """Everything a build needs to know about the person's rows for this spec. Changes nothing.

    ``train`` and ``test`` are rows; ``split`` holds the counts, which add up to the rows in the file. ``asked`` are the
    messages of an approved test the build is scored on; then no row is set aside, and rows that repeat one are left out."""
    rows = rows_of(prepared)
    fits, measured = length_check(tokenizer, spec['language'], limit)
    kept, dropped = usable(rows, spec, fits)
    if asked is None:
        train, test, unused = split_rows(kept, spec['test_cases'], seed, spec['task'] in SORTING)
    else:
        test = []
        train, dropped['repeats_test'], unused = beside_test(kept, asked)
    if unused:
        dropped['reserved'] = unused
    removed_before = len(prepared.get('dropped') or [])
    counts = {reason: len(dropped[reason]) for reason in REASONS if dropped.get(reason)}
    if removed_before:
        counts['removed_before'] = removed_before
    fill = missing_rows(train, spec) if spec['task'] else {}
    return {'rows': rows, 'train': train, 'test': test, 'dropped': dropped, 'fill': fill, 'length_measured': measured,
            'split': {'file_rows': len(rows) + removed_before, 'train': len(train), 'test': len(test), 'dropped': counts,
                      'teacher': sum(fill.values()), 'seed': seed, **({'fixed_test': True} if asked is not None else {})}}


# ---------------------------------------------------------------------------
# The check before the start
# ---------------------------------------------------------------------------

def _snippet(text):
    return text if len(text) <= SNIPPET else text[:SNIPPET - 1] + '…'


def _shown(rows):
    return [{'row': row['row'], 'input': _snippet(row['input']), 'answer': _snippet(row['answer'])} for row in rows[:SHOWN]]


def _check(code, severity, message, rows=(), *, count=None, examples=None, action=None):
    """One problem: a stable code, how many rows, a few of them, and the one thing to do next."""
    return {'code': code, 'severity': severity, 'count': len(rows) if count is None else count, 'rows': [row['row'] for row in rows[:SHOWN]],
            'examples': _shown(rows) if examples is None else examples, 'message': message, 'action': action or {'kind': 'replace'}}


def _exclude(rows):
    return {'kind': 'exclude', 'rows': sorted(row['row'] for row in rows)}


def _plural(count, word):
    return f'{count} {word}{"" if count == 1 else "s"}'


def label_difference(rows, spec):
    """Labels only the examples have and labels only the spec has, or None when they agree. Only sorting jobs have labels to compare."""
    if spec['task'] not in SORTING:
        return None
    counts = Counter(row['answer'] for row in rows if row['answer'])
    wanted = set(map(clean, spec['labels']))
    extra = [{'label': label, 'count': count} for label, count in counts.most_common() if label not in wanted]
    absent = [label for label in spec['labels'] if clean(label) not in counts]
    if not extra and not absent:
        return None
    digest = hashlib.sha256(json.dumps([sorted(counts), sorted(wanted)], ensure_ascii=False).encode()).hexdigest()[:12]
    parts = []
    if extra:
        named = ', '.join(f'{item["label"]} ({item["count"]})' for item in extra[:MAX_LABELS])
        parts.append(f'Your examples also use {named}; those rows would be left out.')
    if absent:
        parts.append(f'Your examples have no rows for {", ".join(absent)}; a teacher model would write them.')
    return {'code': 'labels', 'status': 'different', 'requested': list(spec['labels']), 'actual': digest, 'text': ' '.join(parts),
            'only_in_examples': extra, 'only_in_description': absent}


def checks(seen, spec):
    """The problems in these rows for this spec, blocking ones first. ``seen`` comes from ``examine``."""
    rows, dropped, found = seen['rows'], seen['dropped'], []
    sorting = spec['task'] in SORTING
    table = label_table(rows)
    names = {label_key(item['label']) for item in table['labels']}
    kept = sorted(seen['train'] + seen['test'], key=lambda row: row['row'])
    if not any(row['answer'] for row in rows):
        return [_check('no_answers', 'blocking', 'These examples have no answers to learn from. Choose the column that holds the answer, or another file.', rows)]
    if sorting and len(names) > MAX_LABELS:
        found.append(_check('too_many_labels', 'blocking', f'Your examples use {len(names)} labels and a build can hold {MAX_LABELS}. '
                            'Join labels that mean the same, or build from the rows of the labels that matter most.',
                            [next(row for row in rows if row['answer'] == item['label']) for item in reversed(table['labels'])], count=len(names)))
    long_names = [item['label'] for item in table['labels'] if len(item['label']) > MAX_LABEL_LENGTH] if sorting else []
    if long_names:
        found.append(_check('long_labels', 'blocking', f'{_plural(len(long_names), "label")} of your examples {"is" if len(long_names) == 1 else "are"} '
                            f'longer than {MAX_LABEL_LENGTH} characters. Shorten them in your file.', [r for r in rows if r['answer'] in long_names]))
    left = len(kept)
    if left < LEAST_ROWS and spec['task']:
        found.append(_check('too_few_rows', 'blocking', f'Only {_plural(left, "row")} can be used; a build needs at least {LEAST_ROWS}. Add more examples.',
                            kept or rows, count=left, action={'kind': 'add_rows'}))
    if sorting:
        for merge in table['merges']:
            spelled = ', '.join(merge['labels'])
            found.append(_check('similar_labels', 'warning', f'{spelled} and {merge["into"]} differ only in capitals or spacing. Join them if they mean the same.',
                                [row for row in rows if row['answer'] in merge['labels']], action={'kind': 'merge', 'labels': merge['labels'], 'into': merge['into']}))
    if clash := dropped.get('contradiction'):
        pairs = [_shown(group) for group in contradictions(clash)[:SHOWN]]
        found.append(_check('contradiction', 'warning', f'{_plural(len(clash), "row")} where the same message has different answers. The build leaves them all out, '
                            'because it cannot know which answer is right.', clash, examples=pairs, action=_exclude(clash)))
    for code, text in (
            ('no_answer', 'without a message or an answer. The build leaves them out.'),
            ('unknown_label', 'with an answer that is not one of the labels. The build leaves them out.'),
            ('too_long', 'too long for training here' + ('' if seen['length_measured'] else ' (an estimate)') + '. The build leaves them out.'),
            ('conversation', 'with several turns. A build learns from one message and one answer, so it leaves them out.'),
            ('copy', 'repeating or nearly repeating an earlier row. The build keeps the first of each, so no copy is both learned and tested.')):
        if hit := dropped.get(code):
            found.append(_check(code, 'warning', f'{_plural(len(hit), "row")} {text}', hit, action=_exclude(hit)))
            if code == 'copy':
                for shown, row in zip(found[-1]['examples'], hit, strict=False):
                    shown['copy_of'] = row['copy_of']
    if spec['task'] and seen['fill'] and left:
        named = ', '.join(f'{label} ({n} more)' for label, n in seen['fill'].items()) if sorting else _plural(seen['split']['teacher'], 'more row')
        found.append(_check('short_labels', 'warning', f'Too few rows to train on: {named}. A teacher model writes the missing ones, for training only. '
                            'Your own rows would teach it better.', [row for row in kept if not sorting or row['answer'] in seen['fill']],
                            count=len(seen['fill']), action={'kind': 'add_rows'}))
    if spec['task'] and not seen['split'].get('fixed_test') and LEAST_ROWS <= left and len(seen['test']) < DECISIVE_CASES:
        found.append(_check('small_test', 'warning', f'Only {_plural(len(seen["test"]), "row")} can be set aside for the blind test. Under {DECISIVE_CASES} the result will be '
                            '"Too few cases to tell".', seen['test'], count=len(seen['test']), action={'kind': 'add_rows'}))
    counts = Counter(row['answer'] for row in kept)
    if sorting and len(counts) > 1:
        top, count = counts.most_common(1)[0]
        if count / counts.total() >= DOMINANT_LABEL_SHARE:
            found.append(_check('one_sided', 'warning', f'{round(100 * count / counts.total())}% of the usable rows are {top}. A model can score well by always saying it. '
                                'Add rows of the other labels.', [row for row in kept if row['answer'] == top], count=count, action={'kind': 'add_rows'}))
    private = private_details(rows)
    if private['rows']:
        found.append(_check('private_details', 'note', f'{_plural(private["count"], "row")} with likely private details, such as an email address or a phone number. '
                            'Rows are used on this computer and are never sent to a teacher model.', private['rows'], action=_exclude(private['rows'])))
    return sorted(found, key=lambda item: ('blocking', 'warning', 'note').index(item['severity']))


def private_details(rows):
    """Rows that look like they hold private details, with how many hold each kind. Patterns find common forms, not every one."""
    kinds, hits = Counter(), []
    for row in rows:
        flags = privacy_flags(f'{row["input"]}\n{row["answer"]}')
        if flags:
            kinds.update(flag.removeprefix('pii.') for flag in flags)
            hits.append(row)
    return {'count': len(hits), 'kinds': dict(kinds), 'rows': hits}


def view(prepared, spec, tokenizer=None, asked=None, limit=128):
    """What the start screen and agents are told about these examples: the job, labels, split and checks."""
    seen = examine(prepared, spec, tokenizer, asked=asked, limit=limit)
    table = label_table(seen['rows'])
    private = private_details(seen['rows'])
    answered = [row for row in seen['rows'] if row['answer']]
    return {'job': suggest_job(seen['rows']), 'labels': table['labels'][:50], 'label_count': len(table['labels']), 'merges': table['merges'],
            'unanswered': len(seen['rows']) - len(answered), 'split': seen['split'], 'fill': seen['fill'],
            'difference': label_difference(seen['rows'], spec), 'checks': checks(seen, spec),
            'private_details': {'count': private['count'], 'kinds': private['kinds']}, 'length_measured': seen['length_measured'],
            'sends_rows': False}


def fit_spec(drafted, prepared):
    """Fill a drafted spec from the examples: the job and labels their answers show, and their language when none was named.

    Labels the sentence names stay when they differ from the file's; ``label_difference`` then asks which to use."""
    from modelanvil.runners import model_spec
    rows = rows_of(prepared)
    spec, job = dict(drafted['spec']), suggest_job(rows)
    assumptions = [item for item in drafted['assumptions'] if item['field'] not in ('task', 'labels')]
    said = spec['labels'] if spec['task'] in (*SORTING, 'extraction') else []
    if spec['task'] == 'guardrail' and said == ['allowed', 'violation'] and not all(name in spec['description'].lower() for name in said):
        said = []  # the parser's own default, not something the person wrote
    spec['task'], spec['metric'] = job['task'], model_spec.METRIC_FOR_TASK.get(job['task'])
    if job['task'] is None or job['task'] != drafted['spec']['task']:
        assumptions.append({'field': 'task', 'reason': job['reason']})
    found = [label for label in job['labels'] if len(label) <= MAX_LABEL_LENGTH]
    if len({label_key(label) for label in found}) > MAX_LABELS:
        found = []  # too many to choose for the person; the check says so
    if job['task'] in (*SORTING, 'extraction'):
        same = {label_key(label) for label in said} == {label_key(label) for label in found}
        spec['labels'] = found[:MAX_LABELS] if not said or same or job['task'] == 'extraction' else said
    else:
        spec['labels'] = said if job['task'] is None else []
    if any(item['field'] == 'language' for item in assumptions):
        text = ''.join(row['input'][:200] for row in rows[:200])
        letters = max(1, sum(ch.isalpha() for ch in text))
        script = next((name for low, high, name in model_spec.SCRIPTS if 2 * sum(low <= ch <= high for ch in text) > letters), None)
        if script:
            spec['language'] = script
            assumptions = [item if item['field'] != 'language' else {'field': 'language', 'reason': f'Your examples are written in {script}.'} for item in assumptions]
    return {'spec': model_spec.validate(spec), 'assumptions': assumptions}


def training_records(train, written, recorded=True):
    """The training file of a build: the person's rows, which keep what their dataset version says about who wrote them, and the
    teacher's. ``recorded`` is whether that version says so at all."""
    def record(message, answer, **extra):
        return {'messages': [{'role': 'user', 'content': message}, {'role': 'assistant', 'content': answer}], **extra}
    lines = [record(row['input'], row['answer'], group_id=row['group'], **row_sources.carried(row['mark'], recorded)) for row in train]
    lines += [record(e['input'], e['answer'], written_by=row_sources.TEACHER) for e in written]
    return ''.join(json.dumps(line, ensure_ascii=False) + '\n' for line in lines)
