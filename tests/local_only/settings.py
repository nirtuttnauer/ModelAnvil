"""The ordinary settings, with a tiny random model in place of the real one so a complete build fits in a test."""
from modelanvil.settings import *  # noqa: F403
from modelanvil.settings import INSTALLED_APPS

INSTALLED_APPS = [*INSTALLED_APPS, 'tests.local_only.apps.TinyModel']
