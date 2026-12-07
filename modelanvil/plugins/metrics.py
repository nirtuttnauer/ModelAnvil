"""Declarative evaluation metrics. Plugins choose a kind and bounded options; ModelAnvil interprets them."""
import json
import math
import re
import string
from collections import Counter

ARTICLES = re.compile(r'\b(a|an|the)\b')
NORMALIZE = {'lowercase': True, 'strip_punctuation': True, 'remove_articles': True, 'collapse_whitespace': True}
KINDS = {
    'normalized_match': set(NORMALIZE),
    'token_f1': set(NORMALIZE) | {'threshold'},
    'keyword_coverage': {'threshold', 'separator', 'lowercase'},
    'json_match': {'threshold', 'keys'},
    'length_between': {'min_words', 'max_words'},
}


def _fraction(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def validate_spec(kind, options):
    if kind not in KINDS:
        raise ValueError(f'Use one metric kind of {", ".join(sorted(KINDS))}.')
    if not isinstance(options, dict) or set(options) - KINDS[kind]:
        raise ValueError(f'{kind} supports the options {", ".join(sorted(KINDS[kind])) or "none"}.')
    for key in set(NORMALIZE) & set(options):
        if type(options[key]) is not bool:
            raise ValueError(f'{key} must be true or false.')
    if 'threshold' in options and not _fraction(options['threshold']):
        raise ValueError('threshold must be a number from 0 to 1.')
    if 'separator' in options and (not isinstance(options['separator'], str) or not 1 <= len(options['separator']) <= 4):
        raise ValueError('separator must be 1–4 characters.')
    if 'keys' in options and (not isinstance(options['keys'], list) or not 1 <= len(options['keys']) <= 16
                              or any(not isinstance(k, str) or not 1 <= len(k) <= 64 for k in options['keys'])):
        raise ValueError('keys must list 1–16 JSON keys.')
    for key in ('min_words', 'max_words'):
        if key in options and (type(options[key]) is not int or not 0 <= options[key] <= 100000):
            raise ValueError(f'{key} must be a whole number from 0 to 100000.')
    if kind == 'length_between' and options.get('min_words', 0) > options.get('max_words', 100000):
        raise ValueError('min_words cannot exceed max_words.')
    return {'kind': kind, 'options': options}


def normalize(text, options):
    settings = {**NORMALIZE, **{k: v for k, v in options.items() if k in NORMALIZE}}
    if settings['lowercase']:
        text = text.lower()
    if settings['strip_punctuation']:
        text = text.translate(str.maketrans('', '', string.punctuation))
    if settings['remove_articles']:
        text = ARTICLES.sub(' ', text)
    if settings['collapse_whitespace']:
        text = ' '.join(text.split())
    return text.strip()


def _object(text):
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def score(predicted, expected, spec):
    """Return (score in [0, 1], passed) for one case. Inputs are bounded by the suite validator."""
    validate_spec(spec.get('kind'), spec.get('options', {}))
    kind, options = spec['kind'], spec.get('options', {})
    predicted, expected = (predicted or '')[:16384], (expected or '')[:4096]
    threshold = options.get('threshold', 1.0 if kind == 'json_match' else 0.5)
    if kind == 'normalized_match':
        passed = normalize(predicted, options) == normalize(expected, options)
        return (1.0 if passed else 0.0), passed
    if kind == 'token_f1':
        guess, truth = normalize(predicted, options).split(), normalize(expected, options).split()
        if not guess or not truth:
            value = 1.0 if guess == truth else 0.0
        else:
            common = sum((Counter(guess) & Counter(truth)).values())
            if common == 0:
                value = 0.0
            else:
                precision, recall = common / len(guess), common / len(truth)
                value = 2 * precision * recall / (precision + recall)
        return round(value, 6), value >= threshold
    if kind == 'keyword_coverage':
        separator = options.get('separator', ',')
        lower = options.get('lowercase', True)
        keywords = [k.strip() for k in expected.split(separator) if k.strip()][:64]
        haystack = predicted.lower() if lower else predicted
        if not keywords:
            return 0.0, False
        found = sum((k.lower() if lower else k) in haystack for k in keywords)
        value = found / len(keywords)
        return round(value, 6), value >= threshold
    if kind == 'json_match':
        guess, truth = _object(predicted.strip()), _object(expected.strip())
        if guess is None:
            return 0.0, False
        keys = options.get('keys') or (sorted(truth) if truth else [])
        if not keys:
            return 0.0, False
        matched = sum(1 for k in keys if k in guess and (truth is None or truth.get(k) == guess[k]))
        value = matched / len(keys)
        return round(value, 6), value >= threshold
    words = len(predicted.split())
    passed = options.get('min_words', 0) <= words <= options.get('max_words', 100000)
    return (1.0 if passed else 0.0), passed
