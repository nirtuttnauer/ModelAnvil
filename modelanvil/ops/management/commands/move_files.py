"""Keep this computer's large files in another folder, for example on an external drive (docs/engineering/file-location.md)."""
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from modelanvil import desktop_files, file_location


class Command(BaseCommand):
    help = ('Move models, checkpoints, uploads and starter models to a folder of your choice. The files are copied and checked first. '
            'ModelAnvil uses the new folder from its next start, and deletes the old files then. Without a folder: show where they are.')

    def add_arguments(self, parser):
        parser.add_argument('folder', nargs='?', help='An existing folder. A new folder "ModelAnvil files" is made inside it.')
        choice = parser.add_mutually_exclusive_group()
        choice.add_argument('--back', action='store_true', help='Move the files back into the data folder on this computer.')
        choice.add_argument('--cancel', action='store_true', help='Drop a finished copy that is not in use yet.')
        choice.add_argument('--finish', action='store_true', help='Switch now instead of at the next run_local. Only while ModelAnvil is stopped.')

    def handle(self, *args, **options):
        if not desktop_files.available():
            raise CommandError('This installation sets its own artifact store or database, so its files are not moved from here.')
        if options['folder'] and (options['back'] or options['cancel'] or options['finish']):
            raise CommandError('Name a folder or use one of the options, not both.')
        home = settings.MODELANVIL_HOME
        try:
            if options['cancel']:
                done = file_location.cancel(home)
                self.stdout.write('The copy was deleted. Your files are where they were.' if done else 'There is no finished copy to drop.')
            elif options['finish']:
                self.finish(home)
            elif options['folder'] or options['back']:
                self.move(home, None if options['back'] else options['folder'])
            else:
                self.show(home)
        except (file_location.MoveError, file_location.FilesAway) as error:
            raise CommandError(str(error)) from None

    def move(self, home, chosen):
        if chosen and file_location.find_again(home, chosen):
            self.stdout.write('Found your files there. Restart ModelAnvil to use them.')
            return
        shown = -1

        def progress(done, total):
            nonlocal shown
            percent = 100 * done // total if total else 100
            if percent // 10 != shown:
                shown = percent // 10
                self.stdout.write(f'Copying and checking files: {percent}%')

        try:
            state = file_location.prepare(home, chosen, progress=progress)
        except KeyboardInterrupt:
            raise CommandError('Stopped. Your files are where they were.') from None
        self.stdout.write(f'{state["bytes"] / 1e9:.1f} GB copied and checked. Restart ModelAnvil (run_local) to use the new folder. '
                          'The old files are deleted after that start, and not before.')

    def finish(self, home):
        if not file_location.journal(home):
            raise file_location.MoveError('There are no copied files to switch to.')
        file_location.apply(home)
        file_location.remove_old(home)
        result = file_location.outcome(home) or {}
        if file_location.journal(home):
            raise file_location.MoveError(file_location.AWAY)
        if result.get('result') != 'moved':
            raise file_location.MoveError(result.get('reason') or 'The files were not moved.')
        self.show(home)

    def show(self, home):
        now = file_location.location(home)
        folder = now and now['folder']
        if folder:
            file_location.require(folder)
        size, count = file_location.measure(file_location.pieces(home, folder))
        self.stdout.write(f'Your model files are in {folder or home}: {size / 1e9:.1f} GB in {count} files.')
        state = file_location.journal(home)
        if state and state['state'] == 'ready':
            self.stdout.write(f'A copy is ready in {(state["to"] or {}).get("folder", home)}. Restart ModelAnvil to use it.')
