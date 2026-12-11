"""Read running canaries: promote the ones that served enough answers well, roll back or stop the rest.

Experimental (MODELANVIL_EXPERIMENTAL_CANARY=1). Canaries are also read after every answer they see, so a bad new
version is rolled back as soon as traffic shows it; this command handles the time-based promotions. Run it every
few minutes from cron or the worker host:

    */5 * * * * cd /srv/modelanvil && python manage.py watch_canaries
"""
from django.core.management.base import BaseCommand

from modelanvil.runners import canary


class Command(BaseCommand):
    help = 'Promote, roll back or stop running canaries (experimental).'

    def handle(self, *args, **options):
        if not canary.feature_enabled():
            self.stdout.write(f'Canary rollouts are off. Set {canary.FLAG}=1 to turn them on.')
            return
        report = canary.watch()
        for name, status, reason in report:
            self.stdout.write(f'{name}: {status}' + (f' - {reason}' if reason else ''))
        if not report:
            self.stdout.write('Nothing to decide.')
