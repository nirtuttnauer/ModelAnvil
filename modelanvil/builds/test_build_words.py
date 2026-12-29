"""What the server writes about a build is English; the web app shows it in the reader's language when it knows the sentence.

These tests read the Python sources and fail when they hold a sentence that web/src/i18n/messages/areas/steps.ts has no row for."""
import ast
import re
from pathlib import Path

from django.test import SimpleTestCase

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / 'web/src/i18n/messages/areas/steps.ts'
# Where the sentences are: whole functions, steps and constants. Reasons of failures (``raise``) stay English on purpose.
SOURCES = {
    'modelanvil/builds/pipeline.py': [
        'use_version', '_uses', 'initial_steps', 'pick_teacher', 'check_start', '_write', 'WriteTest', '_written', 'fill_gaps', 'WriteExamples', 'finish_filling',
        'hold_out_own', 'HoldOut', 'advance', 'claim'],
    'modelanvil/builds/steps/approve.py': ['Approve'],
    'modelanvil/builds/steps/train.py': ['Train'],
    'modelanvil/builds/steps/evaluate.py': ['Evaluate', 'finish_preview'],
    'modelanvil/builds/steps/package.py': ['Package'],
    'modelanvil/builds/steps/deploy.py': ['Deploy', 'use_anyway'],
    'modelanvil/builds/progress.py': ['approve'],
    'modelanvil/builds/asking.py': ['ON_CPU'],
    'modelanvil/builds/verdicts.py': ['OUTCOME_WORDS', 'OPPONENTS', 'HELD_BACK', 'versus', 'versus_short', 'evaluation_note'],
    'modelanvil/builds/needs.py': ['FREE_UP', 'disk_message', 'wait_for_disk'],
    'modelanvil/builds/next_version.py': ['plan_for', 'draft_build', 'use'],
    'modelanvil/builds/own_data.py': ['checks', 'label_difference'],
    'modelanvil/runners/model_spec.py': ['METRIC_LABEL', 'own_steps', 'plan'],
}
# Sentences in those functions that a reader of a build never gets.
NOT_SHOWN = (
    'model build %s failed on %s', 'Listing chat models',
    'Blind test of', 'teacher examples',  # names of a test and of a dataset
    'is not available in this project any more', 'now goes to a different address or model', 'ModelAnvil hit an internal error on the "',  # reasons of failures
    'more row',  # a count inside another sentence; build-words.ts finds it by itself
)


def catalog():
    """The English column, places as ``{}``."""
    rows = re.findall(r"^  'steps\.[\w.]+': \[('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")", CATALOG.read_text(encoding='utf-8'), re.M)
    return [ast.literal_eval(row) for row in rows]


def words(node):
    """The written parts of every string under this node, without docstrings and what is raised or logged."""
    if isinstance(node, ast.Raise):
        # A pause is raised too, and is shown as the note of its step.
        if not (isinstance(node.exc, ast.Call) and getattr(node.exc.func, 'id', '') == 'Paused'):
            return
    body = getattr(node, 'body', None)
    skip = body[0] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(node) else None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    for child in ast.iter_child_nodes(node):
        if child is not skip:
            yield from words(child)


def named(tree, name):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return node
        if isinstance(node, ast.Assign) and any(getattr(target, 'id', '') == name for target in node.targets):
            return node.value
    return None


def unknown(text, known):
    """The sentences in ``text`` that no row holds. Settings, keys and single lowercase words are no sentences."""
    if not re.search(r'[a-z]{3,} [a-z]{2,}|^[A-Z][a-z]{3,}\.?$', text):
        return []
    return [part for part in re.split(r'(?<=\.) +', text.strip()) if part.strip(' .') and not any(part.strip().lower() in row.lower() for row in known)]


class BuildWordTests(SimpleTestCase):
    def test_every_sentence_about_a_build_has_its_translations(self):
        known, missing = [re.sub(r'\{\w+\}', '\0', row) for row in catalog()], []
        self.assertGreater(len(known), 150)
        for file, names in SOURCES.items():
            tree = ast.parse((ROOT / file).read_text(encoding='utf-8'))
            for name in names:
                node = named(tree, name)
                self.assertIsNotNone(node, f'{file} has no {name} any more: name the place its sentences moved to.')
                missing += [f'{file}, {name}: {part}' for text in words(node) if text.strip() not in NOT_SHOWN for part in unknown(text, known)]
        self.assertEqual(sorted(set(missing)), [], 'Add a row in all four languages to web/src/i18n/messages/areas/steps.ts.')

    def test_a_new_sentence_is_noticed(self):
        known = ['Finished \0 steps.']
        self.assertEqual(unknown('Finished ', known), [])
        self.assertEqual(unknown(' steps. Now something else.', known), ['Now something else.'])
