"""Re-index knowledge bases whose linked folders changed. Use --watch to keep polling."""
import json
import time

from django.core.management.base import BaseCommand, CommandError
from modelanvil.core.tenancy import reset_context, set_active_project, set_active_tenant
from modelanvil.rag import folder_sync
from modelanvil.rag.models import KnowledgeFolder


class Command(BaseCommand):
    help = 'Sync folder-linked knowledge bases: hash changed files, re-index them and drop removed files.'

    def add_arguments(self, parser):
        parser.add_argument('--folder', help='Only this folder binding UUID.')
        parser.add_argument('--watch', action='store_true', help='Keep polling until interrupted.')
        parser.add_argument('--interval', type=float, default=10.0, help='Seconds between polls with --watch (minimum 1).')
        parser.add_argument('--force', action='store_true', help='Re-extract and re-index every file once.')

    def sync_all(self, options):
        folders = KnowledgeFolder.all_objects.select_related('knowledge_base').order_by('created_at')
        if options['folder']:
            folders = folders.filter(folder_id=options['folder'])
        elif not options['force']:
            folders = folders.filter(watch=True)
        outcomes = []
        for folder in folders:
            reset_context()
            try:
                set_active_tenant(folder.tenant_id)
                if folder.project_id:
                    set_active_project(folder.project_id)
                result = folder_sync.sync(folder, force=options['force'])
                if result['index_built'] or options['verbosity'] > 1:
                    outcomes.append({'folder_id': str(folder.folder_id), **{k: result[k] for k in ('added', 'changed', 'removed', 'index_built', 'index_id')}})
            except ValueError as exc:
                outcomes.append({'folder_id': str(folder.folder_id), 'error': str(exc)})
            finally:
                reset_context()
        return outcomes

    def handle(self, *args, **options):
        if options['folder'] and not KnowledgeFolder.all_objects.filter(folder_id=options['folder']).exists():
            raise CommandError('No folder binding has that ID.')
        interval = max(1.0, options['interval'])
        while True:
            for outcome in self.sync_all(options):
                self.stdout.write(json.dumps(outcome, sort_keys=True))
            if not options['watch']:
                return
            options['force'] = False  # --force applies to the first pass only.
            time.sleep(interval)
