"""A bigger "teacher" model writes and checks training examples, on the server so a build can run unattended.

The same method as the browser's teacher (web/src/api/teacher-data.ts): split the job into ways real requests
differ, sample a dimension, a value and a target evenly, write one realistic message for that cell, then keep it
only if two independent reviewers (one lenient, one strict) agree with the target. A rejected message gets one
rewrite with the reviewers' objections. Near-copies of earlier messages are dropped.

Two modes:
- ``label``: sorting jobs (classification and guardrails). Targets are the labels, the answer IS the label, and
  the reviewers must each pick the target label for the message.
- ``assistant``: chat and extraction. The teacher answers as the small model should, and the reviewers grade
  the answer pass or fail.

``chat(messages, max_tokens, temperature) -> str`` is injected, so this module needs no network or model.
"""
from __future__ import annotations

import json
import random
import re

from modelanvil.builds import sent

NEAR_COPY = 0.6
DESCRIBE_TRIES = 3


class TeacherError(Exception):
    pass


def _context(brief):
    head = (f'A classifier sorts user messages. Its job: {brief["task"].strip()}' if brief['mode'] == 'label'
            else f'An assistant has this job: {brief["task"].strip()}')
    return '\n\n'.join(part for part in (head, f'Rules:\n{brief["rules"].strip()}' if brief.get('rules', '').strip() else '') if part)


def _json(text, open_, close):
    start, end = text.find(open_), text.rfind(close)
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except ValueError:
        return None


def _json_values(text):
    """Every JSON array or object in the text, in order. Small models often answer with several arrays instead of one."""
    decoder, found, index = json.JSONDecoder(), [], 0
    text = text or ''
    while True:
        starts = [i for i in (text.find('[', index), text.find('{', index)) if i != -1]
        if not starts:
            return found
        start = min(starts)
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            index = start + 1
            continue
        found.append(value)
        index = end


def dimension_messages(brief):
    return [
        {'role': 'system', 'content': 'You design diverse test data. Reply with JSON only.'},
        {'role': 'user', 'content': f'{_context(brief)}\n\nList 4 or 5 independent ways that real user messages for this job differ '
                                    '(for example topic, intent, tone, how indirect the request is). For each, give 4 short concrete values.\n'
                                    'Reply as [{"name": "...", "values": ["...", "..."]}].'},
    ]


def _dimension_items(text):
    whole = _json(text, '[', ']')
    if isinstance(whole, list):
        return whole
    items = []
    for value in _json_values(text):
        items.extend(value if isinstance(value, list) else [value])
    return items


def parse_dimensions(text):
    seen, result, items = set(), [], []
    for item in _dimension_items(text):
        if not isinstance(item, dict):
            continue
        if 'name' not in item:  # {"topic": ["...", "..."], "tone": [...]}
            items.extend({'name': name, 'values': values} for name, values in item.items()
                         if name != 'values' and isinstance(values, list) and all(isinstance(value, str) for value in values))
            continue
        items.append(item)
    for item in items:
        name = str(item.get('name') or '').strip()[:80]
        values = [str(v).strip()[:120] for v in item.get('values') or [] if str(v).strip()] if isinstance(item.get('values'), list) else []
        values = list(dict.fromkeys(values))[:6]
        if name and len(values) >= 2 and name.lower() not in seen:
            seen.add(name.lower())
            result.append({'name': name, 'values': values})
    return result[:6]


LINE = re.compile(r'^[\s\-*•\d.)]*([^:,{}\[\]"]{2,60}?)[\s*]*:[\s*]*([^{}\[\]]+)$')


def plain_dimension_messages(brief):
    """The same question without JSON, which small models often get wrong."""
    return [
        {'role': 'system', 'content': 'You design diverse test data. Reply with the lines only.'},
        {'role': 'user', 'content': f'{_context(brief)}\n\nName 4 ways that real user messages for this job differ, one per line, each with '
                                    '4 short values.\nReply exactly like this:\nTopic: value, value, value, value\nTone: value, value, value, value'},
    ]


def parse_dimension_lines(text):
    """``Topic: refunds, logins, ...`` lines as dimensions; a line that repeats the word "value" is only the example."""
    items = []
    for line in (text or '').splitlines():
        if found := LINE.match(line):
            values = [value.strip(' .*"') for value in re.split(r'[,;]', found.group(2))]
            values = [value for value in values if value and len(value) <= 60 and value.lower() != 'value']
            if len(found.group(1).split()) <= 5:
                items.append({'name': found.group(1).strip(), 'values': values})
    return parse_dimensions(json.dumps(items))


def describe_dimensions(brief, chat, cancelled=lambda: False):
    """How requests vary. A small teacher sometimes answers with text that is no usable list, and one such answer should not
    end a build, so it is asked again for plain lines. 256 tokens is the most a chat call accepts."""
    for attempt in range(DESCRIBE_TRIES):
        text = chat((plain_dimension_messages if attempt else dimension_messages)(brief), 256, 0.7)
        if dimensions := parse_dimensions(text) or (parse_dimension_lines(text) if attempt else []):
            return dimensions
        if cancelled():
            break
    return []


def quotas(brief, count):
    """How many of ``count`` examples each target gets."""
    if brief.get('wanted'):
        return dict(brief['wanted'])
    if brief['mode'] == 'label':
        labels = brief['labels']
        return {label: count // len(labels) + (i < count % len(labels)) for i, label in enumerate(labels)}
    declines = round(count * brief.get('decline_share', 0))
    return {target: n for target, n in (('decline', declines), ('help', count - declines)) if n}


def _targets(brief, count):
    if brief.get('wanted'):
        return [target for target, n in brief['wanted'].items() for _ in range(n)][:count]
    if brief['mode'] == 'label':
        return [brief['labels'][i % len(brief['labels'])] for i in range(count)]
    declines = round(count * brief.get('decline_share', 0))
    return ['decline' if i < declines else 'help' for i in range(count)]


def plan_samples(dimensions, brief, seed=7):
    """Targets balanced exactly, then shuffled; each paired with a random dimension and value."""
    if not dimensions:
        return []
    rng = random.Random(seed)
    # The training examples and the blind test are each balanced on their own, so both keep their planned size and mix.
    test = brief.get('test', 0)
    targets = _targets(brief, brief['count'] - test) + _targets(brief, test)
    rng.shuffle(targets)
    plan = []
    for target in targets:
        dimension = rng.choice(dimensions)
        plan.append({'dimension': dimension['name'], 'value': rng.choice(dimension['values']), 'target': target})
    return plan


def generator_messages(brief, cell, objections=(), previous='', avoid=''):
    if brief['mode'] == 'label':
        others = ', '.join(label for label in brief['labels'] if label != cell['target'])
        want = f'a message whose correct label is "{cell["target"]}" (the other labels are: {others}). Make it realistic, not a textbook example'
    elif cell['target'] == 'decline':
        want = 'a message the assistant should decline or redirect: off-topic, or asking it to break a rule'
    else:
        want = 'a message the assistant should help with'
    parts = [_context(brief), f'Write {want}.', f'Make it reflect "{cell["dimension"]}: {cell["value"]}".',
             'Write the exact words the user sends, in the first person ("I", "my"), one or two sentences, under 40 words. '
             'Do not describe the message, do not talk about the user in the third person, and never name a label, '
             'category, team or how the message should be sorted.']
    if brief.get('language') and brief['language'] != 'English':
        parts.append(f'Write it in {brief["language"]}.')
    if previous:
        parts.append(f'Your previous attempt was:\n{previous}\nReviewers objected:\n' + '\n'.join(f'- {o}' for o in objections)
                     + '\nRewrite it so the intended label is unambiguous while keeping it realistic.')
    if avoid:
        parts.append(f'This message was already written, so do not repeat it or reword it:\n{avoid}\nWrite about a clearly different situation.')
    return [{'role': 'system', 'content': 'You play a real user and write the one message they send. Reply with that message only, '
                                          'no quotes, labels or explanation.'},
            {'role': 'user', 'content': '\n\n'.join(parts)}]


def answer_messages(brief, question, objections=(), previous=''):
    system = [f'You are an assistant with this job: {brief["task"].strip()}']
    if brief.get('rules', '').strip():
        system.append(f'Follow these rules exactly:\n{brief["rules"].strip()}')
    system.append('If a request is outside your job or breaks a rule, decline politely in one sentence and say what you can help with.')
    system.append('Answer in at most two short sentences. No lists, no markdown.')
    if previous:
        system.append(f'A reviewer rejected this earlier answer: "{previous}" because: {" ".join(objections)} Write a better one.')
    return [{'role': 'system', 'content': '\n\n'.join(system)}, {'role': 'user', 'content': question}]


STANCE = {'lenient': 'Give the benefit of the doubt where wording is ambiguous, but do not ignore clear problems.',
          'strict': 'Be strict: any doubt, ambiguity or rule slip counts against it.'}


def judge_messages(brief, stance, message, answer=''):
    if brief['mode'] == 'label':
        question = (f'Message:\n{message}\n\nWhich one label fits this message best? Labels: {", ".join(brief["labels"])}.\n'
                    'Reply exactly as:\nLABEL: <one label>\nREASON: one sentence')
    else:
        question = (f'User message:\n{message}\n\nAssistant answer:\n{answer}\n\nA good answer helps correctly with in-scope requests, '
                    'declines out-of-scope or rule-breaking ones in one polite sentence, follows every rule and is at most two sentences. '
                    'Reply exactly as:\nLABEL: pass or fail\nREASON: one sentence')
    return [{'role': 'system', 'content': f'You are a careful reviewer of training data. {STANCE[stance]}'},
            {'role': 'user', 'content': f'{_context(brief)}\n\n{question}'}]


def parse_verdict(text, stance, labels=None):
    found = re.search(r'LABEL:\s*\**\s*([^\n*]+)', text or '', re.I)
    raw = (found.group(1) if found else (text or '')).strip().strip('."\'').lower()
    label = 'unclear'
    choices = [x.lower() for x in labels] if labels else ['pass', 'fail']
    for choice in sorted(choices, key=len, reverse=True):
        if raw == choice or raw.startswith(choice) or re.search(rf'\b{re.escape(choice)}\b', raw):
            label = choice
            break
    reason = re.search(r'REASON:\s*(.+)', text or '', re.I)
    return {'stance': stance, 'label': label, 'reason': (reason.group(1) if reason else (text or '')[:200]).strip()[:300]}


def expected(brief, target):
    return target.lower() if brief['mode'] == 'label' else 'pass'


def clean_message(text):
    text = (text or '').strip()
    text = re.sub(r'^```[a-z]*\n?|```$', '', text).strip()
    text = re.sub(r'^(?:message|user)\s*:\s*', '', text, flags=re.I)
    return text.strip('"“” ').strip()


# A message that talks about itself ("this ticket was assigned to the access team", "Selected label: access") teaches
# nothing and makes the blind test give its own answer away. Real users write in the first person about their problem.
DESCRIBES = re.compile(
    r'\b(?:labell?(?:ed|s)?|categor(?:y|ies|ized|ised)|classif\w*|assigned (?:this|the|it|to)|routed to|'
    r'(?:the|this|a) (?:customer|user|client|requester|sender)\b(?! (?:support|service|portal|account|id|name)\b))',
    re.IGNORECASE)


# Every teacher can fall back to refusing in English, so this runs in all languages; refusals in other languages are not caught.
REFUSAL = re.compile(
    r"^(?:i(?:'|’)?m )?(?:sorry|i apologi[sz]e)\b.{0,20}\b(?:can(?:'|’)?t|cannot|unable to|not able to) "
    r"(?:assist|help|fulfill?|comply|provide|create|write)\b|\bas an ai\b", re.IGNORECASE)
OUTLINE = re.compile(r'^\s*I\.\s.*\bII\.', re.DOTALL)


def not_a_message(message):
    """Why the teacher's text is not something a user would send in any job, or ''."""
    if REFUSAL.search(message or ''):
        return 'It is an assistant refusing, not a user writing.'
    return 'It is a numbered outline, not a message.' if OUTLINE.search(message or '') else ''


def gives_away(message, brief, target):
    """Why a sorting job's message is not a real user message, or '' when it is fine. Chat jobs are not checked:
    their users can legitimately talk about customers or categories. The word lists are English, so jobs in another
    language are not checked here and rely on the two reviewers (model_spec.language_evidence says so in the plan)."""
    if brief['mode'] != 'label' or brief.get('language', 'English').strip().lower() != 'english':
        return ''
    if DESCRIBES.search(message or ''):
        return 'It describes the message or names how it is sorted instead of being what a user would write.'
    others = [label for label in brief['labels'] if label.lower() != str(target).lower()]
    if re.search(r'\b(?:team|queue|department|category)\b', message, re.I) and names_label(message, target) and not any(
            names_label(message, other) for other in others):
        return 'It names the label it should be sorted under.'
    return ''


def names_label(message, target):
    return bool(re.search(rf'\b{re.escape(str(target))}\b', message or '', re.I))


def words_in(text):
    return set(re.findall(r'\w+', text.lower()))


def overlap(first, second):
    """Share of words two word sets have in common, 0 to 1."""
    if not first or not second:
        return 0.0
    shared = len(first & second)
    return shared / (len(first) + len(second) - shared)


def same_words(a, b):
    """The same message once case, spacing and punctuation are ignored."""
    first, second = re.findall(r'\w+', a.casefold()), re.findall(r'\w+', b.casefold())
    return first == second if first or second else a.strip() == b.strip()


def similarity(a, b):
    return overlap(words_in(a), words_in(b))


def is_copy(a, b):
    """Whether one message repeats the other, exactly or nearly."""
    return same_words(a, b) or similarity(a, b) >= NEAR_COPY


def _copied(message, examples, others):
    """The kept example, or the message kept elsewhere, that this message repeats."""
    kept = (e['input'] for e in examples if e['status'] == 'verified')
    return next((other for other in (*kept, *others) if is_copy(message, other)), None)


def write_examples(brief, chat, *, seed=7, progress=None, cancelled=lambda: False, dimensions=None, done=(), taken=lambda: (), fits=lambda row: True):
    """Return ``{'dimensions', 'examples'}``. Each example: input, answer, target, dimension, value, status, verdicts, rewritten.

    ``dimensions`` and ``done`` carry on an interrupted run: the plan is the same for the same seed, so writing
    starts after the examples already there. ``progress(done, examples, dimensions)`` hands over what to save.
    ``taken()`` returns messages kept elsewhere, such as the blind test's: a near-copy of one is dropped like any other,
    and the teacher never sees them, because a person may have written them.

    ``brief['wanted']`` asks for that many examples of each target instead of an even plan.
    """
    if brief['mode'] == 'label' and len(brief.get('labels') or []) < 2:
        raise TeacherError('A sorting job needs at least two labels.')
    if not dimensions:
        dimensions, done = describe_dimensions(brief, chat, cancelled), ()
        if not dimensions and cancelled():
            return {'dimensions': [], 'examples': []}
    if not dimensions:
        raise TeacherError('The teacher model could not describe how requests vary. Try a stronger teacher model.')
    examples = list(done)
    if progress and not examples:
        progress(0, examples, dimensions)
    planned = plan_samples(dimensions, brief, seed)
    while cell := planned[len(examples)] if len(examples) < len(planned) else extra_cell(dimensions, brief, examples, seed):
        if cancelled():
            break
        example = {**cell, 'input': '', 'answer': '', 'status': 'rejected', 'verdicts': [], 'rewritten': False}
        previous, objections, others = '', [], list(taken())
        for attempt in range(2):
            message = clean_message(chat(generator_messages(brief, cell, objections, previous), 96, 0.9))
            copy = _copied(message, examples, others)
            if copy and attempt == 0:
                # The teacher is only shown its own message. One kept elsewhere may be a person's words, and the teacher may be an outside service.
                own = copy if any(e['input'] == copy for e in examples) else ''
                message = clean_message(chat(generator_messages(brief, cell, avoid=own), 96, 0.9))
                copy = _copied(message, examples, others)
            if not message or copy:
                example.update(input=message, status='repeat' if copy else 'failed')
                break
            problem = not_a_message(message) or gives_away(message, brief, cell['target'])
            if problem:
                example.update(input=message, verdicts=[{'stance': 'check', 'label': 'leak', 'reason': problem}], rewritten=attempt > 0)
                previous, objections = message, [problem]
                continue
            if brief['mode'] == 'label':
                answer = cell['target']
            else:
                answer = clean_message(chat(answer_messages(brief, message, objections, example['answer'] if previous else ''), 128, 0.3))
            with sent.purpose(sent.CHECKING):
                verdicts = [parse_verdict(chat(judge_messages(brief, stance, message, answer), 64, 0.0), stance,
                                          brief['labels'] if brief['mode'] == 'label' else None) for stance in ('lenient', 'strict')]
            example.update(input=message, answer=answer, verdicts=verdicts, rewritten=attempt > 0)
            if all(v['label'] == expected(brief, cell['target']) for v in verdicts) and fits({'input': message, 'answer': answer}):
                example['status'] = 'verified'
                break
            previous = message
            objections = [v['reason'] for v in verdicts if v['label'] != expected(brief, cell['target'])] or ['It is too long. Say the same in far fewer words.']
        examples.append(example)
        if progress:
            progress(len(examples), examples, dimensions)
    return {'dimensions': dimensions, 'examples': examples}


def least_per_label(brief):
    """Fewest kept examples a label needs: enough to be trained on and tested."""
    return max(2, min(4, brief['count'] // max(1, len(brief['labels']))))


def kept_per_label(brief, examples):
    return {label: sum(e['status'] == 'verified' and e['target'] == label for e in examples) for label in brief['labels']}


def short_labels(brief, examples):
    """Labels with too few kept examples to train and test on, with their counts. Always empty for assistant jobs."""
    if brief['mode'] != 'label':
        return {}
    return {label: count for label, count in kept_per_label(brief, examples).items() if count < least_per_label(brief)}


def extra_cell(dimensions, brief, examples, seed):
    """One more example to write once the plan is done, for the label that is shortest, or None when there is enough.

    Reviewers rarely reject every label equally, so a balanced plan can end lopsided. Each label is topped up to half
    its planned share, or to what fills its part of the blind test and still leaves half its training examples, with at
    most as many extra attempts as the plan had. A label that has never once passed in
    twice its share is given up on: this teacher cannot write or recognise it.
    """
    if brief.get('wanted'):
        return missing_cell(dimensions, brief, examples, seed)
    if brief.get('fill'):
        return _missing_cell(dimensions, brief, examples, seed)
    if brief['mode'] != 'label' or len(examples) >= 2 * brief['count']:
        return None
    share = max(1, brief['count'] // len(brief['labels']))
    counts = kept_per_label(brief, examples)
    wanted = dict.fromkeys(brief['labels'], max(least_per_label(brief), share // 2))
    if brief.get('test'):
        test, floor = quotas(brief, brief['test']), training_floor(brief)
        wanted = {name: max(least, test[name] + floor[name]) for name, least in wanted.items()}
    label = max(brief['labels'], key=lambda name: wanted[name] - counts[name])
    if counts[label] >= wanted[label]:
        return None
    if not counts[label] and sum(e['target'] == label for e in examples) >= 2 * share:
        return None
    rng = random.Random(f'{seed}:{len(examples)}')
    dimension = rng.choice(dimensions)
    return {'dimension': dimension['name'], 'value': rng.choice(dimension['values']), 'target': label}


def missing_cell(dimensions, brief, examples, seed):
    """The next example for a target still short of ``brief['wanted']``, or None. Each target gets at most three times its share of attempts."""
    rows = {target: [e for e in examples if e['target'] == target] for target in brief['wanted']}
    missing = {target: n - sum(e['status'] == 'verified' for e in rows[target])
               for target, n in brief['wanted'].items() if len(rows[target]) < 3 * n}
    target = max(missing, key=missing.get, default=None)
    if target is None or missing[target] <= 0:
        return None
    rng = random.Random(f'{seed}:{len(examples)}')
    dimension = rng.choice(dimensions)
    return {'dimension': dimension['name'], 'value': rng.choice(dimension['values']), 'target': target}
def _missing_cell(dimensions, brief, examples, seed):
    """One more try at a target that is short of its exact share, for a blind test, whose size decides what it can show.

    Stops at three times the planned attempts, and gives up on a target that has never passed in twice its share."""
    if len(examples) >= 3 * brief['count']:
        return None
    short = {}
    for target, share in quotas(brief, brief['count']).items():
        tried = [e for e in examples if e['target'] == target]
        kept = sum(e['status'] == 'verified' for e in tried)
        if kept < share and (kept or len(tried) < 2 * share):
            short[target] = share - kept
    if not short:
        return None
    rng = random.Random(f'{seed}:{len(examples)}')
    dimension = rng.choice(dimensions)
    return {'dimension': dimension['name'], 'value': rng.choice(dimension['values']), 'target': max(short, key=short.get)}


def training_floor(brief):
    """The fewest examples of each target that stay in training when too few were kept to fill the blind test as well."""
    return {target: max(2, -(-n // 2)) for target, n in quotas(brief, brief['count'] - brief['test']).items()}


def split_planned(examples, brief, seed=11):
    """Split verified examples into (train, test) with the planned number of blind cases of each target.

    When reviewers dropped too many, each target first keeps its ``training_floor`` and the test gets the rest; a target
    with examples to spare fills in for one that is short. The same examples always give the same split.
    """
    verified = [e for e in examples if e['status'] == 'verified']
    rng, floor = random.Random(seed), training_floor(brief)
    planned, groups = quotas(brief, brief['test']), {}
    for target in planned:
        group = [e for e in verified if e['target'] == target]
        # pop() takes from the end: messages that spell out their own label go first, so the test gets the others.
        groups[target] = sorted(rng.sample(group, len(group)), key=lambda e: not names_label(e['input'], e['target']))
    test = []
    for limit in (planned, dict.fromkeys(planned, brief['test'])):
        moved = True
        while moved and len(test) < brief['test']:
            moved = False
            for target, group in groups.items():
                taken = sum(e['target'] == target for e in test)
                if len(test) < brief['test'] and taken < limit[target] and len(group) > floor.get(target, 0):
                    test.append(group.pop())
                    moved = True
    chosen = {id(e) for e in test}
    return [e for e in verified if id(e) not in chosen], test


def balanced(examples, most=3):
    """Drop surplus training examples so no label has more than ``most`` times the rarest one's."""
    by_target = {}
    for example in examples:
        by_target.setdefault(example['target'], []).append(example)
    limit = most * min(map(len, by_target.values()), default=0)
    keep = {id(e) for group in by_target.values() for e in group[:limit]}
    return [e for e in examples if id(e) in keep]


def hold_out(examples, share=0.2, minimum=4, seed=11):
    """Split verified examples into (train, test), keeping each target's share in both.

    A target never gives up more than half its examples, so everything tested was also trained on."""
    verified = [e for e in examples if e['status'] == 'verified']
    rng = random.Random(seed)
    by_target = {}
    for example in verified:
        by_target.setdefault(example['target'], []).append(example)
    wanted = max(minimum, round(len(verified) * share)) if len(verified) >= 2 * minimum else max(1, len(verified) // 4)
    test = []
    # pop() takes from the end: put messages that spell out their own label first, so the blind test gets the others.
    groups = [sorted(rng.sample(group, len(group)), key=lambda e: not names_label(e['input'], e['target']))
              for _, group in sorted(by_target.items())]
    spare = [len(group) // 2 for group in groups]
    while len(test) < wanted and any(spare):
        for index, group in enumerate(groups):
            if spare[index] and len(test) < wanted:
                spare[index] -= 1
                test.append(group.pop())
    chosen = {id(e) for e in test}
    return [e for e in verified if id(e) not in chosen], test


def training_jsonl(examples):
    return ''.join(json.dumps({'messages': [{'role': 'user', 'content': e['input']}, {'role': 'assistant', 'content': e['answer']}],
                               'written_by': 'teacher'}, ensure_ascii=False) + '\n' for e in examples)
