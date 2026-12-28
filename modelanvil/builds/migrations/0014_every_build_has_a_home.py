import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("builds", "0013_homes_for_old_builds"),
    ]

    operations = [
        migrations.AlterField(
            model_name="modelbuild",
            name="model",
            field=models.ForeignKey(on_delete=django.db.models.deletion.RESTRICT, related_name="versions", to="builds.builtmodel"),
        ),
        migrations.AlterField(
            model_name="modelbuild",
            name="version",
            field=models.PositiveIntegerField(),
        ),
    ]
