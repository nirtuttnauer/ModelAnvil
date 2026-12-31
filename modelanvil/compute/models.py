"""Owned external compute; provider secrets and responses never enter these rows."""
from modelanvil.core.ids import uuid7

from django.db import models
from modelanvil.core.models import TenantContextModel


class ComputeAllocation(TenantContextModel):
    class State(models.TextChoices):
        PROVISIONING = "provisioning"
        ACTIVE = "active"
        UNCERTAIN = "uncertain"
        RELEASING = "releasing"
        RELEASED = "released"
        FAILED = "failed"

    allocation_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    request_id = models.UUIDField()
    plugin_id = models.CharField(max_length=100)
    plugin_digest = models.CharField(max_length=64)
    spec = models.JSONField()
    worker = models.OneToOneField("jobs.Worker", on_delete=models.PROTECT)
    provider_resource_id = models.CharField(max_length=128, blank=True)
    provider_status = models.CharField(max_length=32, blank=True)
    state = models.CharField(max_length=16, choices=State.choices, default=State.PROVISIONING)
    release_requested = models.BooleanField(default=False)
    expires_at = models.DateTimeField(db_index=True)
    released_at = models.DateTimeField(null=True)
    error_code = models.CharField(max_length=64, blank=True)
    reservation = models.OneToOneField("budgets.BudgetReservation", on_delete=models.PROTECT)

    class Meta:
        constraints = [models.UniqueConstraint(fields=("tenant_id", "request_id"), name="compute_request_tenant_unique")]
        ordering = ("-created_at", "-id")


class HomeComputer(TenantContextModel):
    """Another computer at home that this installation can send training to (experimental).

    The bearer token issued at pairing is sealed with the installation's secrets key; the
    certificate fingerprint is pinned and checked on every connection.
    """

    computer_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    name = models.CharField(max_length=80)
    helper_id = models.CharField(max_length=64)
    client_id = models.CharField(max_length=64)
    address = models.CharField(max_length=255)
    port = models.PositiveIntegerField()
    fingerprint = models.CharField(max_length=64)
    sealed_token = models.TextField()
    worker = models.OneToOneField("jobs.Worker", on_delete=models.PROTECT, related_name="home_computer")
    last_status = models.JSONField(default=dict, blank=True)
    last_seen_at = models.DateTimeField(null=True, blank=True)
    last_error = models.CharField(max_length=500, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=("tenant_id", "helper_id"), name="home_computer_tenant_helper_unique")]
        ordering = ("name", "id")


class PhoneHelper(TenantContextModel):
    """A phone at home that runs evaluation cases in its browser while it charges (experimental).

    The phone keeps a bearer token issued at pairing; only its SHA-256 is stored here.
    """

    phone_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    name = models.CharField(max_length=80)
    token_hash = models.CharField(max_length=64, unique=True)
    worker = models.OneToOneField("jobs.Worker", on_delete=models.PROTECT, related_name="phone_helper")
    last_state = models.JSONField(default=dict, blank=True)
    last_seen_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ("name", "id")


class PhonePairing(TenantContextModel):
    """A one-time code a phone types to join (experimental). Only the code's SHA-256 is stored."""

    code_hash = models.CharField(max_length=64, unique=True)
    name = models.CharField(max_length=80, blank=True)
    expires_at = models.DateTimeField()
    used_at = models.DateTimeField(null=True, blank=True)


class FrontierRunner(TenantContextModel):
    """A command template for a cluster the owner operates (Slurm, Kubernetes, SSH, torchrun or any command).

    ``environment`` holds non-secret literals only. Secret values are never stored here: ``secret_env`` lists
    variable names whose values come from the server's gitignored ``.env`` or process environment.
    """

    runner_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey("identity.Project", on_delete=models.PROTECT, null=True, blank=True, related_name="frontier_runners")
    name = models.CharField(max_length=120)
    kind = models.CharField(max_length=16, choices=[(kind, kind) for kind in ("slurm", "kubernetes", "ssh", "torchrun", "command")])
    command_template = models.TextField()
    environment = models.JSONField(default=dict, blank=True)
    secret_env = models.JSONField(default=list, blank=True)
    notes = models.TextField(blank=True, default="")
    created_by = models.CharField(max_length=120, blank=True, default="")

    class Meta:
        ordering = ["name", "created_at"]
        constraints = [
            models.UniqueConstraint(fields=("tenant_id", "project", "name"), name="frontier_runner_name_uniq"),
            models.UniqueConstraint(fields=("tenant_id", "name"), condition=models.Q(project__isnull=True),
                                    name="frontier_runner_tenant_name_uniq"),
        ]

    def __str__(self) -> str:
        return f"Frontier runner {self.name}"
