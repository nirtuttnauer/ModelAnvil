from django.apps import AppConfig
from django.db.models.signals import post_migrate, pre_delete


class CoreConfig(AppConfig):
    name = "modelanvil.core"
    label = "core"

    def ready(self) -> None:
        # Import signal registrations so they are wired at startup.
        from modelanvil.core import signals  # noqa: F401
        from modelanvil.core import checks  # noqa: F401
        from modelanvil.core.audit_protection import keep_rules, refuse_removal
        post_migrate.connect(keep_rules, sender=self, dispatch_uid="core.audit_history_rules")
        pre_delete.connect(refuse_removal, sender=self.get_model("AuditEvent"), dispatch_uid="core.audit_history_removal")
