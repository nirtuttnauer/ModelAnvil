from django.db import migrations, models


def leave_old_builds_alone(apps, schema_editor):
    """Builds that ended, or already waited for someone, before notices existed are not announced after the upgrade."""
    apps.get_model("builds", "ModelBuild")._base_manager.filter(status__in=["waiting", "completed", "failed", "cancelled"]).update(noticed="before")


class Migration(migrations.Migration):

    dependencies = [
        ("builds", "0007_working_time"),
    ]

    operations = [
        migrations.AddField(
            model_name="modelbuild",
            name="noticed",
            field=models.CharField(blank=True, default="", max_length=48),
        ),
        migrations.RunPython(leave_old_builds_alone, migrations.RunPython.noop),
    ]
