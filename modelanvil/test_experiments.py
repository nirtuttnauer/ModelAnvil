"""The list of experiments: nothing reads a flag around it, nothing outlives its date, and its page is current."""
import ast
import importlib.util
import re
from datetime import date
from pathlib import Path

from django.conf import settings
from django.test import SimpleTestCase, override_settings

from modelanvil import experiments

ROOT = Path(__file__).resolve().parents[1]
FLAG = re.compile(re.escape(experiments.PREFIX) + r'[A-Z][A-Z_]*')
CUT = ('CHECKED_RL', 'FEDERATED_ADAPTERS', 'HEAD_TO_HEAD')


def product_files(*suffixes):
    """The app, its scripts, deployment files and guides. Recorded evidence and the changelog keep old names."""
    for folder in ('modelanvil', 'scripts', 'web/src', 'web/tests', 'web/e2e', 'desktop', 'deploy', 'docs', '.github'):
        for path in (ROOT / folder).rglob('*'):
            relative = path.relative_to(ROOT).as_posix()
            if path.suffix in suffixes and path.is_file() and not any(
                    part in relative for part in ('node_modules/', '/target/', 'docs/engineering/verification/')):
                yield path
    for name in ('README.md', 'CONTRIBUTING.md', 'Makefile', 'compose.yaml'):
        if (ROOT / name).suffix in suffixes and (ROOT / name).is_file():
            yield ROOT / name


def direct_reads(source):
    """Line numbers where Python code reads an experimental flag itself.

    Naming a flag is allowed in messages, as a dict key and as the target of an assignment, which is how
    scripts turn one on for a program they start.
    """
    tree = ast.parse(source)
    allowed = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            allowed.update(id(key) for key in node.keys)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            allowed.add(id(node.slice))
        elif isinstance(node, ast.JoinedStr):
            allowed.update(id(part) for part in node.values if FLAG.search(str(getattr(part, 'value', ''))))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith(experiments.PREFIX):
            found.append(node.lineno)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in allowed:
            if node.value == experiments.PREFIX or FLAG.fullmatch(node.value):
                found.append(node.lineno)
    return found


def expired(items, today):
    return [f'{item.name} was to be decided by {item.ends}: turn it on for everyone, remove it, or add an Extension with a reason.'
            for item in items if item.ends < today]


class RegistryTests(SimpleTestCase):
    def test_every_entry_says_what_it_is_for_and_who_decides(self):
        for item in experiments.EXPERIMENTS.values():
            with self.subTest(item.name):
                self.assertTrue(all((item.title, item.purpose, item.evidence, item.owner)))
                self.assertTrue(set(item.needs) <= set(experiments.EXPERIMENTS))
                if item.guide:
                    self.assertTrue((ROOT / 'docs' / 'engineering' / item.guide).is_file(), item.guide)

    def test_no_experiment_is_past_its_date(self):
        self.assertEqual(expired(experiments.EXPERIMENTS.values(), date.today()), [])

    def test_an_expired_flag_fails_until_it_is_extended_with_a_reason(self):
        late = experiments.Experiment('LATE', 'Late', 'x', 'y', date(2026, 1, 1))
        self.assertIn('LATE was to be decided by 2026-01-01', expired([late], date(2026, 1, 2))[0])
        self.assertEqual(expired([late], date(2026, 1, 1)), [])
        longer = experiments.Experiment('LATE', 'Late', 'x', 'y', date(2026, 1, 1),
                                        extensions=(experiments.Extension(date(2026, 6, 1), 'Waiting for hardware.'),))
        self.assertEqual(expired([longer], date(2026, 1, 2)), [])

    def test_extensions_move_the_date_and_give_a_reason(self):
        for item in experiments.EXPERIMENTS.values():
            previous = item.decide_by
            for extension in item.extensions:
                with self.subTest(item.name):
                    self.assertGreater(extension.until, previous)
                    self.assertGreaterEqual(len(extension.reason.split()), 3)
                    previous = extension.until

    def test_everything_is_off_unless_set_to_one(self):
        self.assertEqual(set(experiments.from_environment({}).values()), {False})
        self.assertFalse(experiments.enabled('CANARY', {'MODELANVIL_EXPERIMENTAL_CANARY': 'yes'}))
        self.assertTrue(experiments.enabled('CANARY', {'MODELANVIL_EXPERIMENTAL_CANARY': '1'}))
        for item in experiments.EXPERIMENTS.values():
            self.assertTrue(hasattr(settings, item.variable), item.variable)
        with override_settings(MODELANVIL_EXPERIMENTAL_CANARY=True):
            self.assertTrue(experiments.enabled('CANARY'))
        with self.assertRaises(KeyError):
            experiments.enabled('NOT_LISTED', {})

    def test_the_three_cut_features_have_no_flag(self):
        self.assertFalse(set(CUT) & set(experiments.EXPERIMENTS))
        self.assertLessEqual(len(experiments.EXPERIMENTS), 13)


class UseTests(SimpleTestCase):
    def test_no_code_reads_a_flag_outside_the_registry(self):
        found = []
        for path in product_files('.py'):
            if path.name == 'experiments.py' or path.name.startswith('test_'):
                continue
            found += [f'{path.relative_to(ROOT)}:{line}' for line in direct_reads(path.read_text())]
        self.assertEqual(found, [], "Ask experiments.enabled('NAME') instead.")

    def test_the_check_sees_each_way_of_reading_a_flag(self):
        flag = 'MODELANVIL_EXPERIMENTAL_CANARY'
        for code in (f'settings.{flag}', f"os.environ.get('{flag}')", f"os.environ['{flag}']", f"getattr(settings, '{flag}', False)",
                     "os.environ.get('MODELANVIL_EXPERIMENTAL_' + name)", "getattr(settings, f'MODELANVIL_EXPERIMENTAL_{name}')"):
            with self.subTest(code):
                self.assertEqual(direct_reads(code), [1])
        for code in (f"environ = {{'{flag}': '1'}}", f"os.environ['{flag}'] = '1'", f"raise ValueError('Set {flag}=1 first.')"):
            with self.subTest(code):
                self.assertEqual(direct_reads(code), [])

    def test_every_flag_named_in_the_app_and_guides_is_listed(self):
        known = {item.variable for item in experiments.EXPERIMENTS.values()}
        unknown = []
        for path in product_files('.py', '.ts', '.tsx', '.mjs', '.js', '.rs', '.md', '.yml', '.yaml', '.sh', '.json', '.toml', ''):
            if path != Path(__file__).resolve():
                unknown += [f'{path.relative_to(ROOT)}: {flag}' for flag in FLAG.findall(path.read_text(errors='ignore'))
                            if flag not in known]
        self.assertEqual(unknown, [])

    def test_the_page_matches_the_list(self):
        spec = importlib.util.spec_from_file_location('experiments_page', ROOT / 'scripts' / 'experiments_page.py')
        page = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(page)
        self.assertEqual(page.PAGE.read_text(), page.render(), 'Run: python scripts/experiments_page.py')
        self.assertIn('docs/engineering/experiments.md', (ROOT / 'README.md').read_text())
