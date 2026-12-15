"""The assisted-labelling command fills a batch's drafts without a network call."""
from __future__ import annotations

from unittest.mock import Mock, patch

from django.core.management import call_command
from django.test import TestCase

from modelanvil.annotation.models import AnnotationTask, CampaignBatch, LabelSchema, LabelingCampaign
from modelanvil.identity.models import Tenant


class AssistDraftsCommandTests(TestCase):
    def setUp(self):
        self.tenant = Tenant.objects.create(slug='assist-test', name='Assist Test')
        self.schema = LabelSchema.objects.create(tenant_id=self.tenant.tenant_id, name='sentiment',
                                                 kind=LabelSchema.Kind.CLASSIFICATION, classes=['positive', 'negative'])
        self.campaign = LabelingCampaign.objects.create(tenant_id=self.tenant.tenant_id, name='triage',
            seed_mode=LabelingCampaign.SeedMode.MANUAL, label_schema=self.schema)
        self.batch = CampaignBatch.objects.create(tenant_id=self.tenant.tenant_id, campaign=self.campaign, cycle_no=1)
        for index in range(2):
            AnnotationTask.objects.create(tenant_id=self.tenant.tenant_id, campaign=self.campaign,
                batch=self.batch, sample_ref=f'sample-{index}', content={'text': 'This is great.'})

    @patch('modelanvil.annotation.assist.subprocess.run')
    def test_drafts_every_task(self, run):
        run.return_value = Mock(returncode=0, stdout='{"label": "positive", "confidence": 0.9, "rationale": "praise"}', stderr='')
        call_command('assist_drafts', batch_id=self.batch.pk)
        self.batch.refresh_from_db()
        tasks = self.batch.tasks.all()
        self.assertEqual(self.batch.status, CampaignBatch.Status.REVIEWING)
        self.assertEqual([task.status for task in tasks], [AnnotationTask.Status.DRAFTED] * 2)
        self.assertEqual([task.content['draft_prediction']['label'] for task in tasks], ['positive', 'positive'])
        # The free default: OpenCode with the Savant model.
        argv = run.call_args.args[0]
        self.assertEqual(argv[:3], ['opencode', 'run', '--model'])
        self.assertEqual(argv[3], 'opencode-go/subq-savant-1.4-free')

    @patch('modelanvil.annotation.assist.subprocess.run')
    def test_a_failed_call_is_recorded_not_raised(self, run):
        run.side_effect = TimeoutError('slow')
        call_command('assist_drafts', batch_id=self.batch.pk)
        task = self.batch.tasks.order_by('pk').first()
        self.assertIn('error', task.content['draft_prediction'])
        self.assertEqual(task.status, AnnotationTask.Status.DRAFTED)
