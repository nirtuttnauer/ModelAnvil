from django.apps import AppConfig


class LiveConfig(AppConfig):
    name = "modelanvil.live"
    label = "live"
    verbose_name = "Live teamwork"
    default_auto_field = "django.db.models.BigAutoField"
