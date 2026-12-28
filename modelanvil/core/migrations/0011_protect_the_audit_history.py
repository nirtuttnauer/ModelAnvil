"""Rules inside the database that refuse changes to saved events, and the table that opens the one retention route."""
from django.db import migrations, models

from modelanvil.core import audit_protection


def protect(apps, schema_editor):
    audit_protection.install_rules(schema_editor.connection)


def leave_open(apps, schema_editor):
    audit_protection.remove_rules(schema_editor.connection)


class Migration(migrations.Migration):

    dependencies = [('core', '0010_audit_names_who_acted')]

    operations = [
        migrations.CreateModel(
            name='AuditRetention',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('opened_at', models.DateTimeField(auto_now_add=True)),
            ],
        ),
        migrations.RunPython(protect, leave_open),
    ]
