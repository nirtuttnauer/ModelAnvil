"""The web API sits on top of the other packages: it calls them, and they never call it."""
import ast
from pathlib import Path

from django.test import SimpleTestCase

PACKAGE = Path(__file__).resolve().parent
API = 'modelanvil.api'
#: Files that still import the web API. Move what they need into a package below it and take them off this list.
#: Never add a file here.
REMAINING = {
    'annotation/cycles.py',  # starts a training run
    'builds/pipeline.py',  # reads a dataset
}


def is_web(path: Path) -> bool:
    """The web API itself, and the views and routes other packages keep beside their own code."""
    return path.parts[0] == 'api' or path.name in ('views.py', 'urls.py')


def is_test(path: Path) -> bool:
    return path.name == 'tests.py' or path.name.startswith('test_') or 'tests' in path.parts


def imports_api(source: str) -> bool:
    """Whether the code imports the web API anywhere, also inside a function."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module, *(f'{node.module}.{alias.name}' for alias in node.names)]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        if any(name == API or name.startswith(API + '.') for name in names):
            return True
    return False


class LayerTests(SimpleTestCase):
    def test_only_web_code_imports_the_web_api(self):
        found = set()
        for file in PACKAGE.rglob('*.py'):
            path = file.relative_to(PACKAGE)
            if not is_web(path) and not is_test(path) and imports_api(file.read_text(encoding='utf-8')):
                found.add(path.as_posix())
        self.assertEqual(found - REMAINING, set(),
                         'These files import modelanvil.api. Move what they need into a package below the web API and call it from both.')
        self.assertEqual(REMAINING - found, set(), 'These files no longer import modelanvil.api. Take them off REMAINING.')

    def test_every_way_of_importing_is_seen(self):
        for source in ('import modelanvil.api.urls', 'from modelanvil import api', 'from modelanvil.api import urls',
                       'def f():\n    from modelanvil.api.views.tools import x'):
            self.assertTrue(imports_api(source), source)
        for source in ('import modelanvil.apiary', 'from modelanvil.data import api', 'from . import api'):
            self.assertFalse(imports_api(source), source)
