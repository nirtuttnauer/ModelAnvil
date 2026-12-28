from django.db import migrations

from modelanvil.builds.homes import give_homes


class Migration(migrations.Migration):
    """Every build from before models had a home becomes version 1 of its own model."""

    dependencies = [
        ("builds", "0012_built_model"),
    ]

    operations = [
        migrations.RunPython(lambda apps, schema_editor: give_homes(apps), migrations.RunPython.noop),
    ]
