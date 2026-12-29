"""A model build: one spec carried from teacher-written examples to a scored, deployed model without clicks."""
from django.db import models, transaction

from modelanvil.core.ids import uuid7
from modelanvil.core.models import TenantContextModel

# The blind test comes first, so the one decision a person makes is ready minutes after the start. Each build keeps the
# order it started with in ``steps``: older ones write everything first and have a 'hold_out' step instead of 'test'.
STEPS = ('test', 'approve', 'write', 'train', 'evaluate', 'package', 'deploy')
ACTIVE = ('queued', 'running', 'waiting')
TERMINAL = ('completed', 'failed', 'cancelled')


class BuiltModel(TenantContextModel):
    """One model a person builds, with all its versions (docs/decisions/005-one-home-for-each-model.md).

    ``name`` is for people and can change. ``app_name`` is what apps call and stays when the model is renamed."""
    model_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.CASCADE, related_name='built_models')
    name = models.CharField(max_length=80)
    app_name = models.CharField(max_length=48)
    task = models.CharField(max_length=32, blank=True)  # the job every version shares
    last_version = models.PositiveIntegerField(default=0)  # the highest number given out, also to a version that was deleted
    test_version = models.ForeignKey('runners.EvaluationSuiteVersion', on_delete=models.SET_NULL, null=True, blank=True, related_name='built_models')
    # The main deployment. The live version is the one it points at; it is never stored a second time.
    deployment = models.OneToOneField('runners.ModelDeployment', on_delete=models.SET_NULL, null=True, blank=True, related_name='built_model')

    class Meta:
        ordering = ('-created_at', '-pk')
        constraints = [models.UniqueConstraint(fields=('project', 'app_name'), name='built_model_app_name_unique')]


class ModelBuild(TenantContextModel):
    STATUS = [(value, value) for value in ('queued', 'running', 'waiting', 'completed', 'failed', 'cancelled')]

    build_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.CASCADE, related_name='model_builds')
    # The model this build is a version of. Set ``model`` before the first save to add a version to an existing one;
    # left empty, the build starts a new model. The number is given out on the first save.
    model = models.ForeignKey(BuiltModel, on_delete=models.RESTRICT, related_name='versions')
    version = models.PositiveIntegerField()
    output_version = models.ForeignKey('runners.ModelVersion', on_delete=models.SET_NULL, null=True, blank=True, related_name='model_builds')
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
    # The version this one's training rows started from, for a next version. Its live opponent is in ``result['compared']``.
    previous = models.ForeignKey('self', on_delete=models.SET_NULL, null=True, blank=True, related_name='+')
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
    removal_shown_at = models.DateTimeField(null=True, blank=True)  # when an administrator saw that it is about to go (builds/unused.py)

    class Meta:
        ordering = ('-created_at',)
        constraints = [models.UniqueConstraint(fields=('model', 'version'), name='model_build_version_unique')]

    def save(self, *args, **kwargs):
        if not self._state.adding or self.version is not None:
            return super().save(*args, **kwargs)
        from modelanvil.builds import homes
        with transaction.atomic():
            homes.place(self)
            super().save(*args, **kwargs)


class ModelFix(TenantContextModel):
    """A corrected answer that belongs to one model, for its next version to learn.

    Which version learned it is not stored here: builds say so (``result['fixes']``), so a build that fails or is
    cancelled gives its fixes back by itself (builds/fixes.py)."""
    model = models.ForeignKey(BuiltModel, on_delete=models.CASCADE, related_name='fixes')
    example = models.OneToOneField('runners.ChatExample', on_delete=models.CASCADE, related_name='model_fix')
    report_id = models.UUIDField(null=True, blank=True)  # the Inbox item it came from, which expires before the fix does
    chosen = models.BooleanField(default=True)  # whether the next version should learn it

    class Meta:
        ordering = ('created_at', 'pk')
