"""Deploy checks for insecure development defaults."""

from django.core.checks import Error, Tags, register

from modelanvil.core.installation_secrets import NEW_SECRET, is_public_default


@register(Tags.security)
def check_secrets_are_private(app_configs, **kwargs):
    """Refuse secrets that anyone can read in this repository, whatever settings module is used."""
    from django.conf import settings

    return [
        Error(
            f"{name} is an example value from the ModelAnvil source code, so it protects nothing.",
            hint=f"Set {variable} to a value of your own, for example from: {NEW_SECRET}",
            id="modelanvil.E001",
        )
        for name, variable in (("SECRET_KEY", "DJANGO_SECRET_KEY"), ("MODELANVIL_SECRETS_KEY", "MODELANVIL_SECRETS_KEY"))
        if is_public_default(getattr(settings, name, "") or "")
    ]
