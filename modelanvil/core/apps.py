from django.apps import AppConfig
from django.core.servers.basehttp import WSGIServer
from django.db.models.signals import post_migrate, pre_delete


# Connections runserver may keep waiting. A page asks for many things at once, and Django's 10 fill up on a busy
# computer: macOS then resets the next connection and part of the page fails with a 502.
RUNSERVER_QUEUE = 128


class CoreConfig(AppConfig):
    name = "modelanvil.core"
    label = "core"

    def ready(self) -> None:
        # Here and not in manage.py, so a script that starts runserver its own way gets it too.
        WSGIServer.request_queue_size = max(WSGIServer.request_queue_size, RUNSERVER_QUEUE)
        # Import signal registrations so they are wired at startup.
        from modelanvil.core import signals  # noqa: F401
        from modelanvil.core import checks  # noqa: F401
        from modelanvil.core.audit_protection import keep_rules, refuse_removal
        post_migrate.connect(keep_rules, sender=self, dispatch_uid="core.audit_history_rules")
        pre_delete.connect(refuse_removal, sender=self.get_model("AuditEvent"), dispatch_uid="core.audit_history_removal")
