"""Develop plugins: scaffold, validate, try a tool locally and pack a .zip for upload."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from modelanvil.plugins import manifest as bundle
from modelanvil.plugins import registry

TEMPLATE = bundle.BUNDLED_ROOT / '_template'


def load(path):
    path = Path(path)
    try:
        if path.is_file() and path.suffix == '.zip':
            return bundle.load_zip(path.read_bytes())
        return bundle.load_directory(path)
    except bundle.PluginError as exc:
        raise CommandError(str(exc)) from None


pack_bytes = bundle.pack


class Command(BaseCommand):
    help = 'Create, check, try and package ModelAnvil plugins. See docs/plugins.md.'

    def add_arguments(self, parser):
        sub = parser.add_subparsers(dest='action', required=True)
        new = sub.add_parser('new', help='Copy the starter template into a new plugin folder.')
        new.add_argument('id', help='Plugin id: lowercase letters, digits and hyphens.')
        new.add_argument('--name', help='Display name. Defaults to the id in title case.')
        new.add_argument('--dest', default=str(bundle.BUNDLED_ROOT), help='Parent folder (default: plugins/).')
        check = sub.add_parser('validate', help='Validate a plugin folder or .zip and print what it adds.')
        check.add_argument('path')
        tool = sub.add_parser('test-tool', help='Run one tool handler locally in an isolated Python, for development.')
        tool.add_argument('path')
        tool.add_argument('tool')
        tool.add_argument('arguments', help='JSON object of arguments.')
        pack = sub.add_parser('pack', help='Validate and write a .zip ready to upload on the Plugins page.')
        pack.add_argument('path')
        pack.add_argument('-o', '--output', help='Output path (default: <id>-<version>.zip next to the folder).')
        schema = sub.add_parser('schema', help='Print the manifest JSON Schema (or write it with -o).')
        schema.add_argument('-o', '--output')

    def handle(self, *args, action, **options):
        getattr(self, action.replace('-', '_'))(**options)

    def new(self, id, name, dest, **_):
        if not bundle.PLUGIN_ID.fullmatch(id):
            raise CommandError('Plugin ids are 2–48 lowercase letters, digits and hyphens, starting with a letter.')
        target = Path(dest) / id
        if target.exists():
            raise CommandError(f'{target} already exists.')
        shutil.copytree(TEMPLATE, target)
        path = target / bundle.MANIFEST
        manifest = json.loads(path.read_text())
        manifest['id'], manifest['name'] = id, name or id.replace('-', ' ').capitalize()
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
        readme = target / 'readme.md'
        readme.write_text(readme.read_text().replace('My plugin', manifest['name']).replace('my-plugin', id))
        self.stdout.write(self.style.SUCCESS(f'Created {target}'))
        self.stdout.write(f'Next: edit {path}, then run: python manage.py plugin validate {target}')

    def validate(self, path, **_):
        manifest, files = load(path)
        review = bundle.review(manifest)
        self.stdout.write(self.style.SUCCESS(f'{manifest["name"]} {manifest["version"]} ({manifest["id"]}) is valid.'))
        self.stdout.write(f'Digest {bundle.digest(manifest, files)} · {len(files)} files · {sum(len(t.encode()) for t in files.values())} bytes')
        self.stdout.write(f'Permissions: {", ".join(manifest["permissions"]) or "none"}')
        for key, label, name in (('tools', 'Tool', 'name'), ('recipes', 'Recipe', 'name'), ('metrics', 'Metric', 'name'),
                                 ('training_presets', 'Training preset', 'name'), ('panels', 'Panel', 'title')):
            for item in review[key]:
                self.stdout.write(f'  {label}: {item[name]}')

    def test_tool(self, path, tool, arguments, **_):
        manifest, files = load(path)
        try:
            args = json.loads(arguments)
        except ValueError:
            raise CommandError('Arguments must be a JSON object.') from None
        from modelanvil.runners import tool_schema
        item = next((t for t in manifest['contributes'].get('tools', []) if t['name'] == tool), None)
        if item is None:
            raise CommandError(f'No tool named {tool}.')
        try:
            tool_schema.arguments(tool, args, [bundle.descriptor(item)])
            code = registry.wrap(files[item['handler']], args)
        except ValueError as exc:
            raise CommandError(str(exc)) from None
        self.stdout.write('Running in a local isolated Python (not the Docker sandbox; use the Plugins page to test there).')
        done = subprocess.run([sys.executable, '-I', '-S', '-B', '-'], input=code.encode(), capture_output=True, timeout=10)
        okay, content = registry.interpret({'status': 'completed', 'exit_code': done.returncode, 'container_removed': True,
                                            'stdout': done.stdout.decode(), 'stderr': done.stderr.decode()[-2000:]})
        try:
            content = json.dumps(json.loads(content), indent=2, ensure_ascii=False)
        except ValueError:
            pass
        self.stdout.write(content)
        if not okay:
            raise CommandError('The tool failed. Fix the handler and try again.')

    def pack(self, path, output, **_):
        manifest, files = load(path)
        target = Path(output) if output else Path(path).resolve().parent / f'{manifest["id"]}-{manifest["version"]}.zip'
        data = pack_bytes(manifest, files)
        if len(data) > bundle.LIMITS['zip_bytes']:
            raise CommandError('The packed plugin is larger than the 512 KB upload limit.')
        target.write_bytes(data)
        self.stdout.write(self.style.SUCCESS(f'Wrote {target} ({len(data)} bytes). Upload it on the Plugins page.'))

    def schema(self, output, **_):
        from modelanvil.plugins.schema import build
        text = json.dumps(build(), indent=2, ensure_ascii=False) + '\n'
        if output:
            Path(output).write_text(text)
            self.stdout.write(f'Wrote {output}')
        else:
            self.stdout.write(text, ending='')
