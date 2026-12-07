"""Plugins installed into one project. Content is stored inline and frozen by digest."""
from django.db import models

from modelanvil.core.models import TenantContextModel


class InstalledPlugin(TenantContextModel):
    """One validated plugin bundle in one project.

    ``manifest`` and ``files`` are the exact validated bundle; ``digest`` is the
    SHA-256 of both. Runs freeze the digest and fail closed when it changes.
    """

    class Source(models.TextChoices):
        BUNDLED = "bundled"
        UPLOAD = "upload"

    project = models.ForeignKey("identity.Project", on_delete=models.CASCADE, related_name="plugins")
    plugin_id = models.CharField(max_length=48)
    name = models.CharField(max_length=80)
    version = models.CharField(max_length=32)
    manifest = models.JSONField()
    files = models.JSONField()
    digest = models.CharField(max_length=64)
    enabled = models.BooleanField(default=True)
    source = models.CharField(max_length=16, choices=Source.choices)
    installed_by = models.CharField(max_length=128)

    class Meta:
        ordering = ("name", "plugin_id")
        constraints = [models.UniqueConstraint(fields=("tenant_id", "project", "plugin_id"), name="installed_plugin_unique")]
