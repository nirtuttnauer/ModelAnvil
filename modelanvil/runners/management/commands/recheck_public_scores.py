"""Settle finished score re-runs and re-run public scores whose last check is older than FRESH_DAYS.

Experimental (MODELANVIL_EXPERIMENTAL_PUBLIC_MODELS=1 with MODELANVIL_EXPERIMENTAL_EXCHANGE=1). Run it daily:

    0 3 * * * cd /srv/modelanvil && python manage.py recheck_public_scores
"""
from django.core.management.base import BaseCommand

from modelanvil.runners import public_models


class Command(BaseCommand):
    help = 'Re-run the scores of public models whose checks are no longer fresh (experimental).'

    def handle(self, *args, **options):
        if not public_models.enabled():
            self.stdout.write('Public models are off. Set MODELANVIL_EXPERIMENTAL_PUBLIC_MODELS=1 and '
                              'MODELANVIL_EXPERIMENTAL_EXCHANGE=1 to turn them on.')
            return
        from modelanvil.runners.models import ScoreCheck
        public_models.refresh(ScoreCheck.all_objects.filter(status=ScoreCheck.Status.QUEUED, listing__published_at__isnull=False,
                                                            listing__withdrawn_at__isnull=True))
        stale = list(public_models.stale())
        for listing in stale:
            checks = public_models.recheck(listing)
            self.stdout.write(f'{listing.model_version}: re-running {len(checks)} scores')
        if not stale:
            self.stdout.write(f'Every public score was checked within {public_models.FRESH_DAYS} days.')
