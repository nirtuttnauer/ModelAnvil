"""Advance self-improving deployments: finish running cycles and start the ones that are due.

Experimental (MODELANVIL_EXPERIMENTAL_SELF_TRAINING=1). Run it every few minutes from cron or the worker host:

    */5 * * * * cd /srv/modelanvil && python manage.py improve_deployments
"""
from django.core.management.base import BaseCommand

from modelanvil.runners import self_improvement


class Command(BaseCommand):
    help = 'Advance self-improving deployments (experimental).'

    def handle(self, *args, **options):
        if not self_improvement.feature_enabled():
            self.stdout.write(f'Self-improving deployments are off. Set {self_improvement.FLAG}=1 to turn them on.')
            return
        report = self_improvement.tick()
        for name, status, reason in report:
            self.stdout.write(f'{name}: {status}' + (f' - {reason}' if reason else ''))
        if not report:
            self.stdout.write('Nothing to do.')
