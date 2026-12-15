"""Draft labels for a campaign batch with a local coding-agent CLI.

The drafter is pluggable (see :mod:`modelanvil.annotation.assist`); the free
default is OpenCode with the SubQ Savant model:

    manage.py assist_drafts --batch-id 3 --adapter opencode

Every task in the batch gets a ``draft_prediction`` and moves to ``drafted``;
a failed model call is recorded on the task instead of stopping the batch.
"""
from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from modelanvil.annotation import assist
from modelanvil.annotation.campaign_engine import CampaignEngine
from modelanvil.annotation.models import CampaignBatch


class Command(BaseCommand):
    help = "Fill a campaign batch's draft predictions with a local coding-agent CLI."

    def add_arguments(self, parser):
        parser.add_argument('--batch-id', type=int, required=True)
        parser.add_argument('--adapter', default='opencode', choices=[item['name'] for item in assist.ADAPTERS])
        parser.add_argument('--model', default=None, help='Model id for the adapter (default: its configured model)')
        parser.add_argument('--instructions', default='', help='Extra guidance for the labeler')
        parser.add_argument('--timeout', type=int, default=120, help='Seconds per sample')

    def handle(self, *args, **options):
        batch = CampaignBatch.all_objects.filter(pk=options['batch_id']).select_related('campaign__label_schema').first()
        if batch is None:
            raise CommandError('Batch not found.')
        classes = list(batch.campaign.label_schema.classes or [])
        if not classes:
            raise CommandError('The campaign label schema has no classes to choose from.')
        drafter = assist.drafter(classes, adapter_name=options['adapter'], model=options['model'],
                                 instructions=options['instructions'], timeout=options['timeout'])
        count = CampaignEngine().generate_drafts(batch, drafter_fn=drafter)
        self.stdout.write(f'Drafted {count} task(s) with {options["adapter"]}.')
