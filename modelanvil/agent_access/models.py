"""OAuth clients, connections (grants), authorization codes and tokens for agents.

Secrets (codes, access and refresh tokens) are stored as SHA-256 hashes only.
Each grant owns a backing :class:`~modelanvil.identity.models.ApiKey` with the
grant's role and project restriction, so every tool call runs through the same
authentication, tenancy and role checks as the web app. Revoking a grant
deactivates that key and every token at once.
"""
from __future__ import annotations

import hashlib
import secrets
from datetime import timedelta

from django.conf import settings
from django.db import models
from django.utils import timezone

from modelanvil.core.ids import uuid7

ACCESS_TTL = timedelta(hours=1)
REFRESH_TTL = timedelta(days=30)
CODE_TTL = timedelta(minutes=2)
REQUEST_TTL = timedelta(minutes=10)


def digest(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def new_secret(prefix: str) -> tuple[str, str]:
    value = prefix + secrets.token_urlsafe(32)
    return value, digest(value)


class AgentClient(models.Model):
    """An OAuth client: registered on the fly, or described by a metadata document URL."""

    class Kind(models.TextChoices):
        REGISTERED = "registered", "Registered"
        METADATA_DOCUMENT = "metadata_document", "Metadata document"

    id = models.UUIDField(primary_key=True, default=uuid7, editable=False)
    client_id = models.CharField(max_length=512, unique=True)
    kind = models.CharField(max_length=24, choices=Kind.choices, default=Kind.REGISTERED)
    name = models.CharField(max_length=200)
    client_uri = models.CharField(max_length=512, blank=True, default="")
    redirect_uris = models.JSONField(default=list)
    application_type = models.CharField(max_length=16, default="native")
    metadata = models.JSONField(default=dict, blank=True)
    fetched_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ("-created_at",)

    def __str__(self) -> str:
        return f"{self.name} ({self.client_id})"


class AgentAuthorizationRequest(models.Model):
    """A validated authorization request waiting for the person to approve or deny it."""

    id = models.UUIDField(primary_key=True, default=uuid7, editable=False)
    handle = models.CharField(max_length=64, unique=True)
    client = models.ForeignKey(AgentClient, on_delete=models.CASCADE, related_name="requests")
    redirect_uri = models.CharField(max_length=2048)
    state = models.CharField(max_length=1024, blank=True, default="")
    code_challenge = models.CharField(max_length=128)
    scopes = models.JSONField(default=list)
    resource = models.CharField(max_length=2048, blank=True, default="")
    expires_at = models.DateTimeField()
    created_at = models.DateTimeField(default=timezone.now)

    def is_expired(self) -> bool:
        return timezone.now() >= self.expires_at


class AgentGrant(models.Model):
    """One agent's connection to a workspace: who approved it, where, and what it may do."""

    id = models.UUIDField(primary_key=True, default=uuid7, editable=False)
    tenant = models.ForeignKey("identity.Tenant", on_delete=models.CASCADE, related_name="agent_grants")
    project = models.ForeignKey("identity.Project", on_delete=models.CASCADE, null=True, blank=True,
                                related_name="agent_grants")
    client = models.ForeignKey(AgentClient, on_delete=models.PROTECT, related_name="grants")
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, null=True, blank=True,
                             related_name="agent_grants")
    approved_by_key = models.UUIDField(null=True, blank=True)
    api_key = models.OneToOneField("identity.ApiKey", on_delete=models.CASCADE, related_name="agent_grant")
    scopes = models.JSONField(default=list)
    role = models.CharField(max_length=16)
    call_count = models.PositiveIntegerField(default=0)
    last_used_at = models.DateTimeField(null=True, blank=True)
    revoked_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(default=timezone.now)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ("-created_at",)

    @property
    def is_active(self) -> bool:
        return self.revoked_at is None and self.api_key.is_active

    def revoke(self) -> None:
        now = timezone.now()
        self.revoked_at = self.revoked_at or now
        self.save(update_fields=["revoked_at", "updated_at"])
        self.api_key.is_active = False
        self.api_key.save(update_fields=["is_active"])
        self.tokens.filter(revoked_at__isnull=True).update(revoked_at=now)
        self.codes.filter(used_at__isnull=True).update(used_at=now)


class AgentAuthorizationCode(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid7, editable=False)
    grant = models.ForeignKey(AgentGrant, on_delete=models.CASCADE, related_name="codes")
    code_hash = models.CharField(max_length=64, unique=True)
    redirect_uri = models.CharField(max_length=2048)
    code_challenge = models.CharField(max_length=128)
    resource = models.CharField(max_length=2048, blank=True, default="")
    expires_at = models.DateTimeField()
    used_at = models.DateTimeField(null=True, blank=True)


class AgentToken(models.Model):
    class Kind(models.TextChoices):
        ACCESS = "access", "Access"
        REFRESH = "refresh", "Refresh"

    id = models.UUIDField(primary_key=True, default=uuid7, editable=False)
    grant = models.ForeignKey(AgentGrant, on_delete=models.CASCADE, related_name="tokens")
    kind = models.CharField(max_length=8, choices=Kind.choices)
    token_hash = models.CharField(max_length=64, unique=True)
    resource = models.CharField(max_length=2048, blank=True, default="")
    expires_at = models.DateTimeField()
    revoked_at = models.DateTimeField(null=True, blank=True)
    rotated_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        indexes = [models.Index(fields=["grant", "kind"])]

    def usable(self) -> bool:
        return self.revoked_at is None and self.rotated_at is None and timezone.now() < self.expires_at
