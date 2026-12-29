"""Health checks a training set should pass before a small model learns from it.

Exact duplicates are handled by validation and preparation. These checks look for the
quieter problems that make small models learn the wrong thing: the same input with
different replies, near-copies that leak between splits, replies that copy the input,
and label sets where one answer dominates.
"""
import re
import statistics
from collections import Counter, defaultdict

from modelanvil.data.copies import Copies

NEAR_DUPLICATE_SIMILARITY = 0.85
MAX_LABEL_WORDS = 4
MAX_LABELS = 20
DOMINANT_LABEL_SHARE = 0.8
RARE_LABEL_COUNT = 3
SHORT_WINDOW_TOKENS = 128
CHARS_PER_TOKEN = 4
EXAMPLES = 5

_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def normalize(text):
    """Lowercase words only, so case, spacing and punctuation differences disappear."""
    return ' '.join(_WORD.findall(text.lower()))


def split_row(row):
    """Return (input text, reply text) for a prepared row. Plain-text rows have no input."""
    blocks = row.get('blocks') or []
    if not any(block.get('role') for block in blocks):
        return '', '\n'.join(block.get('text') or '' for block in blocks)
    replies = [block.get('text') or '' for block in blocks if block.get('role') == 'assistant']
    context = [block.get('text') or '' for block in blocks if block.get('role') != 'assistant']
    # Earlier assistant turns are part of the input the final reply answers.
    earlier = replies[:-1]
    return '\n'.join(context + earlier), replies[-1] if replies else ''


def estimated_tokens(text):
    return max(1, round(len(text) / CHARS_PER_TOKEN))


def _percentile(values, share):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def _near_duplicates(items):
    """Pairs whose word sets overlap at least NEAR_DUPLICATE_SIMILARITY (Jaccard), skipping exact copies."""
    sets = sorted(((len(words), number, words, key) for number, words, key in items if words), key=lambda item: item[0])
    found, seen = [], set()
    for index, (size, number, words, key) in enumerate(sets):
        for other_size, other, other_words, other_key in sets[index + 1:]:
            if other_size * NEAR_DUPLICATE_SIMILARITY > size:
                break  # Every later set is too large to reach the threshold.
            if key == other_key:
                continue
            overlap = len(words & other_words)
            if overlap / (size + other_size - overlap) >= NEAR_DUPLICATE_SIMILARITY:
                first, second = sorted((number, other))
                if second not in seen:
                    seen.add(second)
                    found.append({'row': second, 'similar_to': first})
    return sorted(found, key=lambda item: item['row'])


def _labels(texts):
    """``[{'label', 'count'}]``, most common first, when the replies are a few short labels; otherwise None."""
    counts = Counter(reply.strip() for _number, prompt, reply in texts if prompt)
    if counts.total() < 10 or len(counts) > MAX_LABELS or any(len(reply.split()) > MAX_LABEL_WORDS for reply in counts):
        return None
    return [{'label': label, 'count': count} for label, count in counts.most_common()]


def _copied_messages(texts, conflicting):
    """Messages to sort that repeat an earlier one, by the rule a build uses when it leaves copies out."""
    asked = [(number, prompt) for number, prompt, _reply in texts if prompt and number not in conflicting]
    known, found = Copies(prompt for _number, prompt in asked), []
    for number, prompt in asked:
        if twin := known.find(prompt):
            found.append({'row': number, 'similar_to': twin[1]})
        else:
            known.add(prompt, number)
    return found


def health_report(numbered_rows):
    """numbered_rows: [(source row number, prepared row)] for rows that passed validation."""
    texts = [(number, *split_row(row)) for number, row in numbered_rows]
    issues = []

    by_input = defaultdict(list)
    for number, prompt, reply in texts:
        if prompt:
            by_input[normalize(prompt)].append((number, reply))
    conflicts = []
    for rows in by_input.values():
        first_number, first_reply = rows[0]
        for number, reply in rows[1:]:
            if normalize(reply) != normalize(first_reply):
                conflicts.append({'row': number, 'conflicts_with': first_number, 'message': f'same input as row {first_number}, different reply'})
    conflicts.sort(key=lambda item: item['row'])
    if conflicts:
        issues.append({'code': 'conflicting_replies', 'severity': 'warning', 'count': len(conflicts),
                       'rows': [item['row'] for item in conflicts[:EXAMPLES]], 'examples': conflicts[:EXAMPLES],
                       'message': 'The same input has different replies. If several answers are fine, keep them. If one is a labeling mistake, fix it: '
                                  'a small model shown both learns to guess between them.'})

    labels = _labels(texts)
    if labels:
        near = _copied_messages(texts, {row for item in conflicts for row in (item['row'], item['conflicts_with'])})
    else:
        items = []
        for number, prompt, reply in texts:
            key = normalize(prompt) + '\x1e' + normalize(reply)
            items.append((number, set(normalize(prompt + ' ' + reply).split()), key))
        conflicting = {item['row'] for item in conflicts}
        near = [item for item in _near_duplicates(items) if item['row'] not in conflicting]
    for item in near:
        item['message'] = f'nearly the same as row {item["similar_to"]}'
    if near:
        issues.append({'code': 'near_duplicates', 'severity': 'warning', 'count': len(near),
                       'rows': [item['row'] for item in near[:EXAMPLES]], 'examples': near[:EXAMPLES],
                       'message': 'These examples are near-copies of earlier ones. They add little to learn from, and a copy that lands in the evaluation split '
                                  'makes scores look better than they are. Remove them or reword them.'})

    echoes = [{'row': number, 'message': 'the reply repeats the input'} for number, prompt, reply in texts
              if prompt and normalize(reply) and normalize(reply) == normalize(prompt)]
    if echoes:
        issues.append({'code': 'echo_replies', 'severity': 'warning', 'count': len(echoes),
                       'rows': [item['row'] for item in echoes[:EXAMPLES]], 'examples': echoes[:EXAMPLES],
                       'message': 'These replies only repeat the input, which teaches the model to copy instead of answer.'})

    if labels:
        top, replies = labels[0], sum(item['count'] for item in labels)
        rare = [item for item in labels if item['count'] < RARE_LABEL_COUNT]
        if len(labels) > 1 and top['count'] / replies >= DOMINANT_LABEL_SHARE:
            issues.append({'code': 'label_imbalance', 'severity': 'warning', 'count': top['count'], 'rows': [],
                           'message': f'"{top["label"]}" is {round(100 * top["count"] / replies)}% of the replies. A small model can score well by always '
                                      'saying it. Add examples of the other answers, or raise their weight when writing data.'})
        if rare:
            names = ', '.join(f'"{item["label"]}"' for item in rare[:EXAMPLES])
            issues.append({'code': 'rare_labels', 'severity': 'warning', 'count': sum(item['count'] for item in rare), 'rows': [],
                           'message': f'{names} {"has" if len(rare) == 1 else "have"} fewer than {RARE_LABEL_COUNT} examples, too few to learn from. '
                                      'Add a few more of each.'})

    lengths = [estimated_tokens(prompt + reply) for _number, prompt, reply in texts]
    length = None
    if lengths:
        length = {'median_tokens': round(statistics.median(lengths)), 'p95_tokens': _percentile(lengths, 0.95), 'max_tokens': max(lengths),
                  'window_tokens': SHORT_WINDOW_TOKENS, 'over_window': sum(1 for value in lengths if value > SHORT_WINDOW_TOKENS),
                  'estimate': f'About {CHARS_PER_TOKEN} characters per token; exact limits are checked when you preview the dataset.'}
    # Every row each one-click fix would remove (the issue lists show only the first few).
    fixable = {code: rows for code, rows in [('conflicting_replies', [item['row'] for item in conflicts]),
                                             ('near_duplicates', [item['row'] for item in near]),
                                             ('echo_replies', [item['row'] for item in echoes])] if rows}
    return {'issues': issues, 'labels': labels, 'length': length, 'checked_rows': len(texts),
            'conflicting_rows': len(conflicts), 'near_duplicate_rows': len(near), 'fixable': fixable}
