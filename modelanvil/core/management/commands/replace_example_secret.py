"""Move saved connections off a secret published in the source code, onto this installation's own.

Local installations used to run with an example secret from the repository, and saved credentials were encrypted
with it. Those example values are public, so this command can open what they sealed and seal it again. It changes
nothing that already opens with the current secret, so it is safe to run on every start and after an interruption.
"""
from django.conf import settings
from django.core.management.base import BaseCommand
from django.db import transaction

from modelanvil.agent_access import secret_box
from modelanvil.core.installation_secrets import PUBLIC_DEFAULTS


def stores():
    """(name, model rows, field, open with a material or the current secret, seal with the current secret)."""
    from cryptography.fernet import InvalidToken

    from modelanvil.agent_access.models import RemoteMcpServer
    from modelanvil.compute.models import HomeComputer
    from modelanvil.runners import hub_accounts, opencode_key
    from modelanvil.runners.models import HubCredential, OpenCodeCredential, SelfImprovementPolicy

    def boxed(row, sealed, material):
        try:
            return secret_box.unseal(sealed, material=material)
        except secret_box.SecretUnavailable:
            return None

    def fernet(box):
        def opened(row, sealed, material):
            try:
                return box(row, material).decrypt(sealed.encode()).decode()
            except (InvalidToken, ValueError):
                return None
        return opened, lambda row, value: box(row, None).encrypt(value.encode()).decode()

    def seal(row, value):
        return secret_box.seal(value)

    return (
        ('Hugging Face account', HubCredential.all_objects, 'token_ciphertext', *fernet(lambda row, material: hub_accounts._fernet(material))),
        ('OpenCode key', OpenCodeCredential.all_objects, 'key_ciphertext',
         *fernet(lambda row, material: opencode_key._box(row.tenant_id, row.project_id, material))),
        ('connected tool server', RemoteMcpServer.objects, 'sealed', boxed, seal),
        ('home computer', HomeComputer.all_objects, 'sealed_token', boxed, seal),
        ('self-improvement key', SelfImprovementPolicy.all_objects, 'sealed_key', boxed, seal),
    )


def earlier_materials():
    materials = sorted(PUBLIC_DEFAULTS)
    # OpenCode keys had a random file of their own while the main secret was an example value.
    try:
        materials.append((settings.MODELANVIL_HOME / 'storage' / 'opencode-sealing-key').read_text().strip())
    except OSError:
        pass
    return [material for material in materials if material]


class Command(BaseCommand):
    help = "Re-encrypt saved connections that were protected with an example secret from the source code."

    def add_arguments(self, parser):
        parser.add_argument('--dry-run', action='store_true', help='Only say what would change.')

    def handle(self, *args, dry_run=False, **options):
        materials, moved, lost = earlier_materials(), [], []
        for name, rows, field, opened, seal in stores():
            for pk in list(rows.exclude(**{field: ''}).values_list('pk', flat=True)):
                with transaction.atomic():
                    row = rows.select_for_update().filter(pk=pk).first()
                    sealed = getattr(row, field) if row else ''
                    if not sealed or opened(row, sealed, None) is not None:
                        continue
                    value = next((found for material in materials if (found := opened(row, sealed, material)) is not None), None)
                    if value is None:
                        lost.append(name)
                        continue
                    if not dry_run:
                        rows.filter(pk=pk).update(**{field: seal(row, value)})
                    moved.append(name)
        for name in sorted(set(moved)):
            self.stdout.write(f'{name}: {moved.count(name)} {"would be " if dry_run else ""}re-encrypted with this installation\'s own secret.')
        if moved:
            self.stdout.write(self.style.WARNING(
                'These credentials were protected with a value anyone can read in the source code. If someone else could '
                'copy this database or a backup of it, replace them at the service they belong to.'))
        for name in sorted(set(lost)):
            self.stdout.write(self.style.WARNING(
                f'{name}: {lost.count(name)} could not be read with this installation\'s secret. Connect again in Settings, '
                'or start with the secret that was used before.'))
        if not moved and not lost:
            self.stdout.write('Saved connections already use this installation\'s own secret.')
