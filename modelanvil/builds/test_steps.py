"""The rules that keep build steps apart (docs/decisions/006-one-object-for-each-build-step.md)."""
import ast
from pathlib import Path

from django.test import SimpleTestCase

from modelanvil.builds import pipeline
from modelanvil.builds.models import STEPS, ModelBuild

HERE = Path(__file__).parent
SHARED = ('asking', 'keys', 'needs', 'progress', 'source_rows', 'verdicts')
STEP_FILES = sorted(path.stem for path in (HERE / 'steps').glob('*.py') if path.stem not in ('__init__', 'base'))
# Goes away when the steps that write move to steps/.
KNOWN = {('steps/evaluate.py', 'pipeline')}


def imported(file):
    """The names of build modules a file imports, also inside functions."""
    found = set()
    for node in ast.walk(ast.parse((HERE / file).read_text(encoding='utf-8'))):
        if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('modelanvil.builds'):
            rest = node.module.removeprefix('modelanvil.builds').strip('.')
            found |= {rest.split('.')[-1]} if rest and rest != 'steps' else {alias.name for alias in node.names}
        elif isinstance(node, ast.Import):
            found |= {alias.name.split('.')[-1] for alias in node.names if alias.name.startswith('modelanvil.builds')}
    return found


class StepRules(SimpleTestCase):
    def test_steps_and_what_they_share_know_nothing_of_the_runner_or_of_other_steps(self):
        wrong = set()
        for name in STEP_FILES:
            wrong |= {(f'steps/{name}.py', other) for other in imported(f'steps/{name}.py') & {'pipeline', *STEP_FILES} - {name}}
        for name in SHARED:
            wrong |= {(f'{name}.py', other) for other in imported(f'{name}.py') & {'pipeline', 'base', *STEP_FILES}}
        self.assertEqual(wrong, KNOWN)

    def test_every_step_a_build_can_have_is_known(self):
        self.assertEqual(set(pipeline.KINDS), {*STEPS, 'hold_out'})  # hold_out: builds from before the test was written first
        for kind in pipeline.KINDS.values():
            self.assertTrue(kind.title and kind.__doc__)

    def test_only_training_goes_on_between_two_passes(self):
        build = ModelBuild(training_run='r1')
        self.assertEqual([kind.id for kind in pipeline.KINDS.values() if kind.works_elsewhere(build)], ['train'])
        build.in_line = True  # the computer trains something else first
        self.assertFalse(pipeline.KINDS['train'].works_elsewhere(build))
        self.assertFalse(pipeline.KINDS['train'].works_elsewhere(ModelBuild()))
