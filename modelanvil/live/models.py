"""Short-lived record of a change a teammate made, for the live channel to fan out.

Every successful write through the API leaves one row. The live server tails the
table and tells everyone else in the same project, so their screens refresh
without a reload. Rows are pruned after an hour; they are not an audit log.
"""

from django.db import models


class LiveChange(models.Model):
    id = models.BigAutoField(primary_key=True)
    tenant_id = models.UUIDField(db_index=True)
    # None: a workspace-wide change (teammates, budgets), sent to every project.
    project_id = models.UUIDField(null=True, blank=True)
    # The API key that made the change; its holder's own screens skip the event.
    actor_key_id = models.UUIDField(null=True, blank=True)
    actor_user_id = models.CharField(max_length=64, blank=True, default="")
    actor_name = models.CharField(max_length=120, blank=True, default="")
    method = models.CharField(max_length=8)
    # First path segment after /api/v1/, e.g. "datasets". Never ids or query text.
    resource = models.CharField(max_length=64)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["id"]

    def __str__(self) -> str:
        return f"{self.method} {self.resource} by {self.actor_name or 'someone'}"
