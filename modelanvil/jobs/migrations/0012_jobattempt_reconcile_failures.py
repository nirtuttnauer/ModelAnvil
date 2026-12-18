from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('jobs', '0011_exclusive_device_claim'),
    ]

    operations = [
        migrations.AddField(
            model_name='jobattempt',
            name='reconcile_failures',
            field=models.PositiveSmallIntegerField(default=0),
        ),
    ]
