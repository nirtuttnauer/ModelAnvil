from django.db import migrations


def count(apps, schema_editor):
    """A refused deletion used to keep the names of what was in the way. Keep only how many there were."""
    table = apps.get_model("core", "Deletion")
    for row in table._base_manager.filter(state="refused"):
        if "names" in row.summary:
            names = row.summary.pop("names")
            table._base_manager.filter(pk=row.pk).update(summary={**row.summary, "count": len(names)})


class Migration(migrations.Migration):
    dependencies = [("core", "0013_unused_build_limit")]

    operations = [migrations.RunPython(count, migrations.RunPython.noop)]
