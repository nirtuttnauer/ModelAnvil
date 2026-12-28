"""A model build: one spec carried from teacher-written examples to a scored, deployed model without clicks."""
from django.db import models

from modelanvil.core.ids import uuid7
from modelanvil.core.models import TenantContextModel

# The blind test comes first, so the one decision a person makes is ready minutes after the start. Each build keeps the
# order it started with in ``steps``: older ones write everything first and have a 'hold_out' step instead of 'test'.
STEPS = ('test', 'approve', 'write', 'train', 'evaluate', 'package', 'deploy')
ACTIVE = ('queued', 'running', 'waiting')
TERMINAL = ('completed', 'failed', 'cancelled')


class ModelBuild(TenantContextModel):
    STATUS = [(value, value) for value in ('queued', 'running', 'waiting', 'completed', 'failed', 'cancelled')]

    build_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.CASCADE, related_name='model_builds')
    name = models.CharField(max_length=48)
    spec = models.JSONField()
    plan = models.JSONField(default=dict)
    status = models.CharField(max_length=16, choices=STATUS, default='queued', db_index=True)
    step = models.CharField(max_length=16, default='test')
    steps = models.JSONField(default=list)
    review = models.CharField(max_length=8, default='me')  # 'me': wait for approval; 'skip': go straight on
    deploy_policy = models.CharField(max_length=16, default='if_better')  # 'if_better' or 'never'
    teacher_model = models.CharField(max_length=128, blank=True)
    teacher_choice = models.JSONField(default=dict, blank=True)  # who may write the examples (builds/teachers.py); empty: started before this was saved
    sent = models.JSONField(default=dict, blank=True)  # calls to connected models, without their text (builds/sent.py); empty: not recorded
    examples = models.JSONField(default=list, blank=True)  # what the model trains on (older builds: the blind test's as well)
    test_examples = models.JSONField(default=list, blank=True)  # everything written for the blind test, kept or not
    test_cases = models.JSONField(default=list, blank=True)
    removed_cases = models.JSONField(default=list, blank=True)  # taken out of the blind test by a person; can be put back
    test_version = models.ForeignKey('runners.EvaluationSuiteVersion', on_delete=models.RESTRICT, null=True, blank=True, related_name='model_builds')
    dataset_revision = models.PositiveIntegerField(null=True, blank=True)
    training_run = models.CharField(max_length=64, blank=True)
    result = models.JSONField(default=dict, blank=True)
    error = models.TextField(blank=True)
    host = models.CharField(max_length=255, default='localhost')
    # The dataset version a build learns from, for a build from the person's own rows; both stay empty for a described one.
    # ``source`` pins its digest and columns, so the build can tell if the version it was started from is gone.
    source_revision = models.ForeignKey('artifacts.DatasetRevision', on_delete=models.SET_NULL, null=True, blank=True, related_name='+')
    source = models.JSONField(default=dict, blank=True)
    agent_key = models.ForeignKey('identity.ApiKey', on_delete=models.SET_NULL, null=True, blank=True, related_name='+')
    created_by = models.CharField(max_length=128, blank=True)
    approved_at = models.DateTimeField(null=True, blank=True)
    approved_by = models.JSONField(default=dict, blank=True)  # {'name', 'agent'}: the person, and the agent they approved through
    claimed_until = models.DateTimeField(null=True, blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    # Time spent working, without sleep, waiting or being stopped: {'seconds': {step: seconds}, 'at': last training check}.
    # Empty for builds from before it was counted.
    work = models.JSONField(default=dict, blank=True)
    # Whether the runner's computer is kept awake: {'state': stay_awake.ON or UNSUPPORTED, 'at': when it last said so}.
    awake = models.JSONField(default=dict, blank=True)
    noticed = models.CharField(max_length=48, blank=True, default='')  # the last thing announced, see builds/notices.py

    class Meta:
        ordering = ('-created_at',)
