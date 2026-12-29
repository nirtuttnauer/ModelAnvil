"""Turn a paragraph that describes a model into an editable model spec and a build plan.

"Sort support tickets into billing, bugs and other, in Hebrew" becomes a spec (task, labels, language,
success metric) plus the steps that build it, with a training plan from the advisor for the computer it will run on.
A build trains the one model picked for this computer and serves it from here, so a size, device or speed the
description asks for is compared with what will really happen (``comparison``) instead of being offered as a setting.

Parsing is deterministic: plain rules over the words, no model and no network. Anything the rules
had to guess is listed in ``assumptions`` so the person can correct it before anything runs.
The spec changes nothing by itself.
"""
from __future__ import annotations

import re
import unicodedata

TASKS = ('classification', 'extraction', 'guardrail', 'chat')
DEVICES = ('phone', 'browser', 'laptop', 'server')
METRIC_FOR_TASK = {'classification': 'label', 'guardrail': 'label', 'extraction': 'json_match', 'chat': 'token_f1'}
EXAMPLE_COUNTS = (12, 24, 48)  # examples to train on
TEST_COUNTS = (30, 60, 100)  # blind test cases, written on top of the training examples; under 30 no verdict is possible
# Seconds a teacher takes to write and review one example, [fast, slow], until this installation has a build to learn from.
WRITING_PACE = (10.0, 20.0)
# Jobs whose result can be scored fairly: the answer is one of a few labels. The others are previews: the build shows
# both models' answers side by side, gives no verdict and never deploys by itself. Extraction moves to supported by
# adding it here, once it passes its gate on real documents.
SUPPORTED_JOBS = ('classification', 'guardrail')
PREVIEW_REASON = {
    'chat': 'Good replies can use different words, so a score would mislead. You compare the answers yourself.',
    'extraction': 'Pulling out fields has not been proven on real documents yet. You compare the answers yourself.',
}
# Largest size a description can sensibly name. It is a request to compare with, not a setting.
MAX_PARAMETERS = 10_000_000_000_000
# A size counts as met when the trained model is within this share of it ("1.7B" for 1.71B).
SIZE_TOLERANCE = 0.1
MAX_DESCRIPTION = 2000
MAX_LABELS = 12

# What is recorded about building in each language. 'tested' needs at least 30 checked cases measured against English;
# 'weak' means there is some evidence but not enough, or poor results; any language not listed is 'not_tested'.
_ENGLISH_CHECKS = ('The checks that catch messages which describe themselves or give their label away read English only; '
                   'here the two reviewers are the only check.')
LANGUAGE_EVIDENCE = {
    'English': ('weak', 'Four builds in English are recorded. Three did better than their base model, on 9 test cases each, '
                        'and one did worse, on 4. That is too few to call it tested.'),
    'Spanish': ('not_tested', 'One build in Spanish is recorded. It got 33 of 40 messages right and its base model 12, but no fluent '
                              f'reader has checked those messages. {_ENGLISH_CHECKS}'),
    'German': ('not_tested', 'One build in German is recorded. It got 31 of 40 messages right and its base model 12, but no fluent '
                             f'reader has checked those messages. {_ENGLISH_CHECKS}'),
    'Hebrew': ('not_tested', 'One build in Hebrew is recorded. It stopped before training, because 41 of its 48 examples were too long. '
                             f'{_ENGLISH_CHECKS}'),
}
# About how many characters of one message fit in a training example, from docs/engineering/language-evidence.md.
# Training refuses a longer example instead of cutting it, so one long message stops the build.
MESSAGE_ROOM = {'English': 410, 'Hebrew': 80, 'Spanish': 240, 'German': 240}

LANGUAGES = {
    'english': 'English', 'hebrew': 'Hebrew', 'arabic': 'Arabic', 'spanish': 'Spanish', 'german': 'German',
    'french': 'French', 'italian': 'Italian', 'portuguese': 'Portuguese', 'dutch': 'Dutch', 'russian': 'Russian',
    'ukrainian': 'Ukrainian', 'polish': 'Polish', 'turkish': 'Turkish', 'japanese': 'Japanese', 'korean': 'Korean',
    'chinese': 'Chinese', 'hindi': 'Hindi', 'greek': 'Greek', 'swedish': 'Swedish',
    'español': 'Spanish', 'deutsch': 'German', 'עברית': 'Hebrew',
}
SCRIPTS = (('֐', '׿', 'Hebrew'), ('؀', 'ۿ', 'Arabic'), ('Ѐ', 'ӿ', 'Russian'),
           ('぀', 'ヿ', 'Japanese'), ('가', '힯', 'Korean'), ('一', '鿿', 'Chinese'))

WORDS = {
    'guardrail': ('guardrail', 'moderate', 'moderation', 'flag ', 'flags ', 'block ', 'blocks ', 'unsafe',
                  'toxic', 'jailbreak', 'prompt injection', 'violat', 'לחסום', 'חוסם', 'לסמן', 'מסמן', 'marcar', 'markier'),
    'extraction': ('extract', 'pull out', 'pulls out', 'parse', 'parses', 'fields', 'json', 'structured',
                   'fill in', 'fills in', 'לחלץ', 'מחלץ', 'extraer', 'extrahier'),
    'classification': ('classif', 'triage', 'categor', 'route', 'routes', 'routing', 'label', 'tag ', 'tags ', 'sort ',
                       'sorts ', 'detect', 'sentiment', 'intent', 'spam', 'priorit', 'decide whether', 'yes or no', 'sí o no', 'ja oder nein', 'כן או לא',
                       'ממיין', 'למיין', 'מסווג', 'לסווג', 'clasific', 'sortier', 'klassifiz'),
    'chat': ('answer', 'reply', 'replies', 'respond', 'chatbot', 'assistant', 'explain', 'summar', 'translat', 'rewrite',
             'write ', 'writes ', 'draft', 'לענות', 'עונה', 'לכתוב', 'לסכם', 'לתרגם', 'responde', 'contesta', 'resum', 'traduc',
             'antworte', 'beantworte', 'zusammenfass', 'übersetz'),
}
# Where the description wants the model to run. Only places count ("on a phone"), not topics ("sort phone and cloud bills").
PLACE = r'\b(?:on|in|inside|for|to|onto)\s+(?:(?:a|an|the|my|our|your|their|any|every)\s+)?(?:\w+\s+)?'
DEVICE_WORDS = (
    ('phone', re.compile(PLACE + r'(?:phones?|mobiles?|iphones?|android)\b|\bon[- ]device\b|\ben (?:un|el|mi) (?:teléfono|móvil)\b|'
                                 r'\bauf (?:dem|einem|meinem) (?:handy|smartphone)\b|(?:על|ב)[־ ]?ה?טלפון', re.IGNORECASE)),
    ('browser', re.compile(PLACE + r'(?:browsers?|web ?pages?)\b|\b(?:in-browser|wasm|webgpu)\b|\ben (?:un|el|mi) navegador\b|'
                                   r'\b(?:im|in einem) browser\b|בדפדפן', re.IGNORECASE)),
    ('server', re.compile(PLACE + r'(?:servers?|cloud|kubernetes)\b|\ben (?:un|el|la|mi) (?:servidor|nube)\b|'
                                  r'\bauf (?:dem|einem|meinem) server\b|\bin der cloud\b|(?:על|ב)[־ ]?ה?(?:שרת|ענן)', re.IGNORECASE)),
    ('laptop', re.compile(PLACE + r'(?:laptops?|macbooks?|mac|desktop|computer)\b|\b(?:offline|locally)\b', re.IGNORECASE)),
)
LIST_INTRO = re.compile(
    r'(?:\binto\b|\bas\b(?! (?:a|an|the|well|fast|quickly|possible)\b)|\bbetween\b|\blabels?\s*:|\bcategories\s*:|'
    r'\bclasses\s*:|\bfields?\s*:|(?<=\w):|\bextract(?:s|ing)?(?: the)?|\bpull(?:s|ing)? out(?: the)?|\bpull(?:s|ing)?(?: the)?(?=\s[^.;!?\n]*\bout of\b))\s+(.+?)(?:[.;!?\n]|$)',
    re.IGNORECASE)
SIZE = re.compile(r'(?<![\w.])(\d+(?:\.\d+)?)(?:\s?(m|b)\b|\s?(million|billion)[\s-]+(?:param|weight))', re.IGNORECASE)
LATENCY = re.compile(r'\b(?:under|below|within|less than|in)\s+(\d+(?:\.\d+)?)\s*(ms|milliseconds?|s|secs?|seconds?)\b',
                     re.IGNORECASE)
STOP = re.compile(r'\b(?:in|on|for|from|with|that|which|using|running|and runs?|runs?|under|so|to run)\b.*$', re.IGNORECASE)


def _has(text, words):
    return any(word in text for word in words)


def _task(lower):
    """The job the words describe, or None when they don't say, so the person is asked instead of getting a guess."""
    return next((task for task in ('guardrail', 'extraction', 'classification', 'chat') if _has(lower, WORDS[task])), None)


def _language(text, lower):
    for key, name in LANGUAGES.items():
        if re.search(rf'\b{key}\b', lower):
            return name, False
    for low, high, name in SCRIPTS:
        if any(low <= ch <= high for ch in text):
            return name, False
    return 'English', True


def _device(text):
    """Where the description asks for the model to run, or None when it doesn't say."""
    return next((device for device, words in DEVICE_WORDS if words.search(text)), None)


def _size(text):
    """The model size the description asks for, or None."""
    match = SIZE.search(text)
    if not match:
        return None
    unit = (match.group(2) or match.group(3)).lower()
    value = int(float(match.group(1)) * (1e9 if unit in ('b', 'billion') else 1e6))
    return value if 1 <= value <= MAX_PARAMETERS else None


def _latency(text):
    match = LATENCY.search(text)
    if not match:
        return None
    value = float(match.group(1))
    return int(value if match.group(2).lower().startswith('m') else value * 1000)


# "Pull A, B and C out of emails": the list ends at "out of", which elsewhere can be part of a label ("out of stock").
OUT_OF = re.compile(r'\bout of\b.*$', re.IGNORECASE)


# "..., in Hebrew, on a phone" at the end of a list says how the model should work; it is not a label.
IN_LANGUAGE = re.compile(rf'^(?:in |en |auf |ב)(?:{"|".join(LANGUAGES)})$', re.IGNORECASE)


def _is_request(part):
    return bool(IN_LANGUAGE.match(part)) or any(words.search(part) for _, words in DEVICE_WORDS)


def _items(phrase, *, pulled=False):
    if pulled:
        phrase = OUT_OF.sub('', phrase)
    phrase = STOP.sub('', phrase).strip(' :,')
    parts = re.split(r'\s*,\s*|\s+(?:and|or|vs\.?|versus|y|o|und|oder|או)\s+|\s*/\s*', phrase)
    items = []
    for part in parts:
        part = re.sub(r'^(?:and|or|the|a|an)\s+', '', part.strip(' "\'()'), flags=re.IGNORECASE).strip()
        if part and not _is_request(part) and len(part.split()) <= 4 and len(part) <= 40 and part.lower() not in (i.lower() for i in items):
            items.append(part)
    return items[:MAX_LABELS] if len(items) >= 2 or (items and ',' in phrase) else []


def _labels(text):
    for match in LIST_INTRO.finditer(text):
        items = _items(match.group(1), pulled=match.group(0).lower().startswith('pull'))
        if items:
            return items
    return []


def _slug(text, task):
    text = ''.join(ch for ch in unicodedata.normalize('NFKD', text) if not unicodedata.combining(ch))
    words = [w for w in re.findall(r'[a-z0-9]+', text.lower()) if w not in {
        'a', 'an', 'the', 'my', 'our', 'that', 'which', 'model', 'small', 'tiny', 'i', 'want', 'need', 'and', 'or', 'in',
        'on', 'to', 'for', 'of', 'it', 'runs', 'run', 'with', 'into', 'as', 'm', 'b'} and not w.isdigit() and not re.fullmatch(r'\d+[mb]', w)]
    name = '-'.join(words[:4]) or task or 'model'
    return name[:48].strip('-') or task or 'model'


BIDI_MARKS = re.compile('[\u200e\u200f\u202a-\u202e\u2066-\u2069]')  # invisible; text pasted from a right-to-left page brings them


def clean_name(name):
    """The name a person gives a model, in any language. Apps call the model by ``app_name``."""
    name = unicodedata.normalize('NFC', BIDI_MARKS.sub('', name)).strip() if isinstance(name, str) else ''
    if not 0 < len(name) <= 48 or not name.isprintable() or not any(ch.isalnum() for ch in name):
        raise ValueError('Give the model a name of up to 48 characters, with at least one letter or digit.')
    return name


def app_name(name, spec):
    """The name apps call a model by, which goes into addresses: small Latin letters, digits and dashes. A name in other
    letters can't be spelled that way, so the description names it, or else the job."""
    from modelanvil.runners.deployments import NAME, suggested_name
    if NAME.match(name):
        return name
    latin = ''.join(ch for ch in unicodedata.normalize('NFKD', name.casefold()) if not unicodedata.combining(ch))
    if any(ch.isalnum() and not ch.isascii() for ch in latin):
        return suggested_name(_slug(spec.get('description') or '', spec.get('task')))
    return suggested_name(latin)


def teacher_brief(spec):
    """The brief the teacher-written examples start from (web/src/api/teacher-data.ts TeacherBrief)."""
    rules = []
    if spec['task'] == 'guardrail':
        rules.append('Flag any message that breaks the purpose above. Allow everything else.')
    elif spec['task'] == 'classification' and spec['labels']:
        rules.append(f'Reply with exactly one label and nothing else: {", ".join(spec["labels"])}.')
    elif spec['task'] == 'extraction':
        keys = ', '.join(spec['labels']) if spec['labels'] else 'the fields the request asks for'
        rules.append(f'Reply with one JSON object only, with these keys: {keys}. Use null for a missing value.')
    else:
        rules.append('Keep answers short and specific.')
    if spec['language'] != 'English':
        rules.append(f'Write every message and every answer in {spec["language"]}.')
    return {'mode': 'guardrail' if spec['task'] == 'guardrail' else 'assistant', 'task': spec['description'],
            'rules': '\n'.join(rules), 'count': spec['examples']}


def draft(description):
    """Read a paragraph and return ``{'spec', 'assumptions'}``. Raises ValueError on an unusable description."""
    if not isinstance(description, str) or len(description.strip()) < 12:
        raise ValueError('Describe the model in a sentence or two, for example "Sort support tickets into billing, bugs and other".')
    text = description.strip()
    if len(text) > MAX_DESCRIPTION:
        raise ValueError(f'Keep the description under {MAX_DESCRIPTION:,} characters.')
    lower = text.lower()
    assumptions = []
    task = _task(lower)
    if task is None:
        assumptions.append({'field': 'task', 'reason': 'The description does not say which job this is. Choose one.'})
    language, guessed = _language(text, lower)
    if guessed:
        assumptions.append({'field': 'language', 'reason': 'No language was named, so examples will be written in English.'})
    labels = _labels(text)
    if task == 'guardrail' and not labels:
        labels = ['allowed', 'violation']
    if task == 'classification' and not labels:
        assumptions.append({'field': 'labels', 'reason': 'No list of labels was found. Add the labels the model should choose from.'})
    if task == 'extraction' and not labels:
        assumptions.append({'field': 'labels', 'reason': 'No list of fields was found. Add the fields the model should pull out.'})
    spec = {'name': _slug(text, task), 'description': text, 'task': task, 'labels': labels, 'language': language,
            'parameters': _size(text), 'device': _device(text), 'latency_ms': _latency(text),
            'metric': METRIC_FOR_TASK.get(task), 'examples': EXAMPLE_COUNTS[-1], 'test_cases': TEST_COUNTS[0]}
    return {'spec': validate(spec), 'assumptions': assumptions}


def validate(spec):
    """Check an edited spec and return a clean copy. Raises ValueError with a message people can act on.

    ``task`` may be None while the person has not chosen the job yet. ``parameters``, ``device`` and ``latency_ms`` are
    what was asked for, or None; they never change which model is trained or where it runs.
    """
    if not isinstance(spec, dict):
        raise ValueError('Send the spec as an object.')
    allowed = {'name', 'description', 'task', 'labels', 'language', 'parameters', 'device', 'latency_ms', 'metric', 'examples', 'test_cases'}
    if set(spec) - allowed:
        raise ValueError(f'Unknown spec fields: {", ".join(sorted(set(spec) - allowed))}.')
    description = spec.get('description')
    if not isinstance(description, str) or not 12 <= len(description.strip()) <= MAX_DESCRIPTION:
        raise ValueError(f'The description needs 12 to {MAX_DESCRIPTION:,} characters.')
    task = spec.get('task')
    if task is not None and task not in TASKS:
        raise ValueError(f'Task must be one of: {", ".join(TASKS)}.')
    labels = spec.get('labels') or []
    if not isinstance(labels, list) or len(labels) > MAX_LABELS or any(not isinstance(x, str) or not 0 < len(x.strip()) <= 40 for x in labels):
        raise ValueError(f'Use at most {MAX_LABELS} labels, each 1 to 40 characters.')
    labels = list(dict.fromkeys(x.strip() for x in labels))
    if task in ('classification', 'guardrail') and len(labels) == 1:
        raise ValueError('A model that sorts needs at least two labels.')
    language = spec.get('language')
    if not isinstance(language, str) or not 0 < len(language.strip()) <= 40:
        raise ValueError('Name the language the model works in.')
    parameters = spec.get('parameters')
    if parameters is not None and (type(parameters) is not int or not 1 <= parameters <= MAX_PARAMETERS):
        raise ValueError('The requested size must be a whole number of parameters, or left out.')
    device = spec.get('device')
    if device is not None and device not in DEVICES:
        raise ValueError(f'Device must be one of: {", ".join(DEVICES)}.')
    latency = spec.get('latency_ms')
    if latency is not None and (type(latency) is not int or not 1 <= latency <= 600_000):
        raise ValueError('Latency must be a whole number of milliseconds, up to 10 minutes.')
    metric = spec.get('metric') or METRIC_FOR_TASK.get(task)
    # 'regex' needs a pattern, which a spec has no field for, so builds score with the other three.
    if metric not in ('label', 'json_match', 'token_f1') and not (task is None and metric is None):
        raise ValueError('Metric must be label, json_match or token_f1.')
    examples = spec.get('examples', EXAMPLE_COUNTS[-1])
    if examples not in EXAMPLE_COUNTS:
        raise ValueError(f'Examples must be one of: {", ".join(map(str, EXAMPLE_COUNTS))}.')
    test_cases = spec.get('test_cases', TEST_COUNTS[0])
    if test_cases not in TEST_COUNTS:
        raise ValueError(f'Blind test cases must be one of: {", ".join(map(str, TEST_COUNTS))}.')
    name = clean_name(spec.get('name') or _slug(description, task))
    return {'name': name, 'description': description.strip(), 'task': task, 'labels': labels, 'language': language.strip(),
            'parameters': parameters, 'device': device, 'latency_ms': latency, 'metric': metric, 'examples': examples,
            'test_cases': test_cases}


def _backend(device):
    from modelanvil.runners.training.advisor import BACKENDS
    backend = (device or '').split(':')[0]
    return backend if backend in BACKENDS else 'cpu'


def guided_base():
    """The model this computer fine-tunes in the guided path (and in builds), as ``{'name', 'parameters'}``."""
    from modelanvil.runners.training import hf_runtime
    from modelanvil.runners.training.managed import recommended_source
    source = recommended_source()
    large = source == hf_runtime.LARGE_GUIDED_SOURCE
    return {'name': source['repo_id'].split('/')[-1], 'parameters': 1_710_000_000 if large else 135_000_000}


def is_preview(task):
    """Whether a job is only a preview: answers side by side, no verdict, never deployed by the build."""
    return task not in SUPPORTED_JOBS


def language_evidence(language):
    """What is known about building in this language: ``{'language', 'level', 'note', 'message_characters'}``."""
    known = {name.lower(): name for name in (*MESSAGE_ROOM, *LANGUAGE_EVIDENCE)}
    name = known.get(language.strip().lower(), language.strip())
    level, note = LANGUAGE_EVIDENCE.get(name) or (
        'not_tested', f'No build in {name} has been recorded, so nobody knows how well it works. {_ENGLISH_CHECKS}')
    room = MESSAGE_ROOM.get(name)
    if room:
        note += f' Messages of up to about {room} characters fit in training; a longer one stops the build.'
    return {'language': name, 'level': level, 'note': note, 'message_characters': room}


def _size_text(parameters):
    return f'{parameters / 1e9:.3g}B' if parameters >= 1e9 else f'{parameters / 1e6:.3g}M'


def compare(spec, base):
    """Each thing the description asked for beside what the build will do, as rows with a stable ``code``.

    ``status`` is 'met', 'different' or 'not_measured'. Things nobody asked for have no row.
    """
    rows = []
    if spec['parameters'] is not None:
        met = abs(spec['parameters'] - base['parameters']) <= SIZE_TOLERANCE * base['parameters']
        rows.append({'code': 'model_size', 'status': 'met' if met else 'different', 'requested': spec['parameters'], 'actual': base['parameters'],
                     'text': f'You asked for {_size_text(spec["parameters"])} parameters. This computer trains {base["name"]}, '
                             f'which has {_size_text(base["parameters"])}.'})
    if spec['device'] is not None:
        from django.conf import settings
        # The desktop app and a development checkout run on the person's own computer; a production install is a server.
        own = settings.MODELANVIL_DESKTOP or settings.DEBUG
        met = own if spec['device'] == 'laptop' else spec['device'] == 'server' and not settings.MODELANVIL_DESKTOP
        rows.append({'code': 'device', 'status': 'met' if met else 'different', 'requested': spec['device'], 'actual': 'this_computer',
                     'text': f'You asked for a model that runs on a {spec["device"]}. It will run on this computer, where ModelAnvil runs.'})
    if spec['latency_ms'] is not None:
        rows.append({'code': 'response_time', 'status': 'not_measured', 'requested': spec['latency_ms'], 'actual': None,
                     'text': f'You asked for answers within {spec["latency_ms"]:,} ms. The build cannot promise that. It times your model '
                             'on the blind test, on this computer, and shows the result.'})
    return rows


def differences(plan):
    """The requests a plan will not meet. A build starts only once the person has accepted them."""
    return [row for row in plan.get('comparison') or [] if row['status'] == 'different']


def difference_keys(plan):
    """Names each difference with what the build will do instead, so agreeing to one plan never agrees to a changed one."""
    return [f'{row["code"]}:{row["actual"]}' for row in differences(plan)]


def writing(spec, pace=None, own=None, fixed=None):
    """How many examples the teacher writes and about how long that takes, as ``minutes: [low, high]``.
    ``test_minutes`` is the part before a person can check the blind test, which is written first.

    ``pace`` is the seconds per example measured on this installation's earlier builds, or None for a first guess.
    With the person's ``own`` rows it writes only the training rows that are missing, never a test case."""
    if own is not None:
        spec = {'examples': own['split']['teacher'], 'test_cases': 0}
    test = 0 if fixed else spec['test_cases']
    total = spec['examples'] + test
    low, high = (pace * 0.8, pace * 1.25) if pace else WRITING_PACE
    return {'examples': total, 'training': spec['examples'], 'test': test, 'measured': bool(pace),
            'minutes': [round(total * low / 60, 1), round(total * high / 60, 1)],
            'test_minutes': [round(test * low / 60, 1), round(test * high / 60, 1)]}


def own_steps(own, writer, write, minutes, fixed=None):
    """The first steps of a build from the person's own rows: the blind test comes out of the file before anything is written,
    unless the build is scored on an approved test."""
    split = own['split']
    left_out = sum(split['dropped'].values())
    repeats = split['dropped'].get('repeats_test', 0)
    return {
        'test': {'detail': f'Version {fixed["version"]} of "{fixed["name"]}", {fixed["cases"]} cases. The model is scored on the same questions as the ones before it. '
                           + (f'{repeats} of your rows match its cases, so they are left out of training.' if repeats else 'None of your rows match its cases.')} if fixed else
                {'title': 'Set aside a blind test from your examples',
                 'detail': f'{split["test"]} of your {split["file_rows"]} rows are set aside, spread over the labels. Training never sees them, and no teacher model does.'
                           + (f' {left_out} rows are left out; the check of your examples says why.' if left_out else '')},
        'approve': {'detail': 'The one step that needs you: correct, remove or add cases until the test asks for the right thing, then approve it. The build trains once you approve.'},
        'write': {'title': 'Fill labels that are short',
                  'detail': (f'{writer} {write["examples"]} more examples, only for training and only for what your rows are short of. It sees your description and '
                             f'labels, never your rows. This takes about {minutes[0]} to {minutes[1]} minutes.') if write['examples'] else
                            'Not needed. Your own rows are enough, so no teacher model is used.'},
    }


def plan(spec, compute=None, trains=None, pace=None, teacher=None, deploy='if_better', own=None, fixed=None):
    """The build plan for a validated spec on a computer described by ``host_status()``, or None while the job is not chosen.

    ``trains`` is the model this computer fine-tunes; it defaults to ``guided_base()``, whatever size was asked for.
    ``teacher`` comes from ``builds.teachers.in_plan()``, None until someone chose; ``deploy`` is the build's 'if_better' or 'never'.
    ``own`` is ``own_data.view()`` for a build from the person's own rows.
    ``fixed`` is an approved test version to use instead of writing one (``fixed_tests.view()``).
    """
    from modelanvil.runners.training import advisor
    if spec['task'] is None:
        return None
    compute = compute or {}
    warnings = []
    base = trains or guided_base()
    preview = is_preview(spec['task'])
    backend = _backend(compute.get('device'))
    # Specs saved before the test was counted separately get the default test size.
    spec = {'test_cases': TEST_COUNTS[0], **spec}
    training_examples = own['split']['train'] + own['split']['teacher'] if own else spec['examples']
    if own and not own['split']['teacher']:
        teacher = None  # nothing to write, so no teacher receives anything
    outside = teacher if teacher and teacher['outside'] else None
    writer = f'{outside["name"]}, a model outside this computer, writes' if outside else 'A teacher model writes'
    write = writing(spec, pace, own, fixed)
    write_low = max(1, round(write['minutes'][0]))
    write_high = max(write_low + 1, round(write['minutes'][1]))
    test_low = max(1, round(write['test_minutes'][0]))
    test_high = max(test_low + 1, round(write['test_minutes'][1]))
    charge = (f' Your description, its rules and labels, and every example it writes are sent to {outside["provider"]}, which may charge you: usually {CALLS_PER_EXAMPLE} requests for each example.'
              if outside else '')
    advice = None
    try:
        result = advisor.recommend(parameters=base['parameters'], backend=backend, memory_bytes=compute.get('memory_bytes') or None,
                                   examples=max(1, training_examples), task='classification' if spec['task'] in ('classification', 'guardrail') else 'chat')
        advice = {'method': result['plan']['method'], 'epochs': result['plan']['epochs'], 'steps': result['plan']['steps'],
                  'learning_rate': result['plan']['learning_rate'], 'minutes': result['minutes'],
                  'fits': result['memory']['fit'], 'backend': backend, 'warnings': result['warnings']}
    except (ValueError, KeyError, TypeError) as exc:
        warnings.append(f'Training settings could not be planned yet: {exc}')
    steps = [
        ({'id': 'test', 'title': 'Use an approved blind test', 'automatic': True,
          'detail': f'Version {fixed["version"]} of "{fixed["name"]}", {fixed["cases"]} cases. The model is scored on the same questions as the ones before it. Training never sees them.'} if fixed else
         {'id': 'test', 'title': 'Write the blind test', 'automatic': True,
         'detail': f'{writer} {write["test"]} {spec["language"]} test cases first, spread over the labels. Two reviewers check each one and drop any they disagree on. '
                   f'This takes about {test_low} to {test_high} minutes. Training never sees them.'
                   + ('' if preview else f' Fewer than {TEST_COUNTS[0]} cannot show which model is better.')
                   + charge}),
        {'id': 'approve', 'title': 'You check the blind test', 'automatic': False,
         'detail': 'The one step that needs you: correct, remove or add cases until the test asks for the right thing, then approve it. '
                   'The build writes its training examples meanwhile, and trains once you approve.'},
        {'id': 'write', 'title': 'Write training examples', 'automatic': True,
         'detail': (f'{writer} {write["training"]} varied {spec["language"]} examples to train on. Two reviewers check each one and drop any they disagree on. '
                    f'This takes about {write_low} to {write_high} minutes.{charge}') if fixed else
                   f'The same teacher writes {write["training"]} varied examples to train on, checked the same way. '
                   f'With the blind test, writing takes about {write_low} to {write_high} minutes.'},
        {'id': 'train', 'title': 'Train', 'automatic': True,
         'detail': f'{base["name"]} learns from the examples that pass review, up to {training_examples}. A tenth of them only check its progress.'},
        ({'id': 'evaluate', 'title': 'Answer the blind test side by side', 'automatic': True,
          'detail': 'Both models answer the blind test. You read the answers next to each other; there is no score or verdict.'} if preview else
         {'id': 'evaluate', 'title': 'Score it against the base model', 'automatic': True,
          'detail': f'Both answer the blind test. Scored by {METRIC_LABEL[spec["metric"]]}, and called better only when the difference is too large to be chance.'}),
        {'id': 'package', 'title': 'Make it ready to use', 'automatic': True,
         'detail': 'It answers from this computer. Export a smaller file from Models when you need one for another device.'},
        ({'id': 'deploy', 'title': 'Going live is up to you', 'automatic': True,
          'detail': 'A build never puts a preview live. If you like its answers, make it live from its page.'} if preview else
         {'id': 'deploy', 'title': 'Going live is up to you', 'automatic': True,
          'detail': 'This build does not put its result live. If the result is good, make it live from its page.'} if deploy == 'never' else
         {'id': 'deploy', 'title': 'Put it live, with a way back', 'automatic': True,
          'detail': 'Your apps get it only if it scored better than the base model. The version before it stays one click away.'}),
    ]
    if own:
        changed = own_steps(own, writer, write, (write_low, write_high), fixed)
        steps = [{**step, **changed.get(step['id'], {})} for step in steps]
        train = next(step for step in steps if step['id'] == 'train')
        train['detail'] = (f'{base["name"]} learns from {own["split"]["train"]} of your rows' + (f' and {own["split"]["teacher"]} written ones' if own['split']['teacher'] else '')
                           + '. A tenth of them only check its progress.')
    different = compare(spec, base) + ([own['difference']] if own and own['difference'] else [])
    return {'base_model': base, 'support': {'level': 'preview' if preview else 'supported', 'reason': PREVIEW_REASON.get(spec['task'], '') if preview else ''},
            'comparison': different, 'language': language_evidence(spec['language']),
            'teacher': teacher, 'advice': advice, 'writing': write, 'steps': steps, 'warnings': warnings, 'teacher_brief': teacher_brief(spec)}


# One to write, one for a reply's answer and two to review; a rejected example is tried once more (builds/teacher.py).
CALLS_PER_EXAMPLE = '3 to 8'
METRIC_LABEL = {'label': 'exact label accuracy', 'json_match': 'share of fields extracted exactly',
                'token_f1': 'word overlap with the reference answer', 'regex': 'a pattern match'}
