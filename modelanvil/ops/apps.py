from django.apps import AppConfig


class OpsConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "modelanvil.ops"
    verbose_name = "ModelAnvil Operations"

    def ready(self) -> None:
        from modelanvil.ops import signals

        signals.connect()
