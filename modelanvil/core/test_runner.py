import logging

from django.db import connection
from django.test.runner import DiscoverRunner


class Runner(DiscoverRunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # SQLite runs do not select pg tests. `--tag=pg` still runs them.
        if connection.vendor != "postgresql" and "pg" not in self.tags:
            self.exclude_tags.add("pg")

    def setup_test_environment(self, **kwargs):
        super().setup_test_environment(**kwargs)
        # Tests create many jobs and runs; keep their INFO events off the console.
        # The in-app log buffer still records them.
        for handler in logging.getLogger("modelanvil.events").handlers:
            if type(handler) is logging.StreamHandler:
                handler.setLevel(logging.WARNING)
