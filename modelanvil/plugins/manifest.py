"""Validate plugin bundles (manifest plus text files). Nothing here executes plugin content."""
import hashlib
import io
import json
import re
import stat
import zipfile
from pathlib import Path, PurePosixPath

SCHEMA = 'modelanvil.plugin.v1'
MANIFEST = 'modelanvil-plugin.json'
BUNDLED_ROOT = Path(__file__).resolve().parents[2] / 'plugins'
PLUGIN_ID = re.compile(r'^[a-z][a-z0-9-]{1,47}$')
ITEM_ID = re.compile(r'^[a-z][a-z0-9_-]{0,31}$')
VERSION = re.compile(r'^(0|[1-9]\d{0,3})\.(0|[1-9]\d{0,3})\.(0|[1-9]\d{0,3})$')
FILE_PATH = re.compile(r'^[a-z0-9][a-z0-9_.-]{0,63}(/[a-z0-9][a-z0-9_.-]{0,63}){0,3}$')
PERMISSIONS = ('sandbox', 'ui_panel')
PLACEMENTS = ('overview', 'evaluation', 'recipes', 'training')
TRAINING_RECIPES = ('full_sft', 'lora_adapter', 'qlora_adapter', 'continued_pretraining', 'scratch_pretraining')
LIMITS = {'files': 32, 'file_bytes': 64 * 1024, 'plugin_bytes': 256 * 1024, 'zip_bytes': 512 * 1024,
          'handler_bytes': 4096, 'tools': 8, 'recipes': 8, 'metrics': 8, 'panels': 4, 'training_presets': 12}
TOP_FIELDS = {'$schema', 'schema', 'id', 'name', 'version', 'description', 'author', 'license', 'homepage', 'permissions', 'contributes'}
REQUIRED = {'schema', 'id', 'name', 'version', 'description', 'permissions', 'contributes'}


class PluginError(ValueError):
    pass


def digest(manifest, files):
    raw = json.dumps({'manifest': manifest, 'files': files}, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _text(value, limit, label, *, required=True):
    if value is None and not required:
        return
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise PluginError(f'{label} must be 1–{limit} characters.')


def _file(files, path, label, *, suffix):
    if not isinstance(path, str) or not FILE_PATH.fullmatch(path) or not path.endswith(suffix):
        raise PluginError(f'{label} must name a {suffix} file in the plugin.')
    if path not in files:
        raise PluginError(f'{label} points to {path}, which is not in the plugin.')
    return files[path]


def _items(contributes, key, required_fields, optional_fields=()):
    items = contributes.get(key, [])
    if not isinstance(items, list) or len(items) > LIMITS[key]:
        raise PluginError(f'A plugin can contribute at most {LIMITS[key]} {key}.')
    seen = set()
    for item in items:
        if not isinstance(item, dict) or set(item) - set(required_fields) - set(optional_fields) or set(required_fields) - set(item):
            raise PluginError(f'Each of {key} needs exactly: {", ".join(sorted(required_fields))}.')
        key_field = 'name' if key == 'tools' else 'id'
        if item[key_field] in seen:
            raise PluginError(f'Two {key} share the {key_field} {item[key_field]!r}.')
        seen.add(item[key_field])
    return items


def _tools(contributes, files):
    from modelanvil.runners import tool_schema
    items = _items(contributes, 'tools', {'name', 'description', 'parameters', 'handler'})
    for item in items:
        if not isinstance(item['name'], str) or not tool_schema.NAME.fullmatch(item['name']) or item['name'] == 'python':
            raise PluginError('Tool names use letters, digits and underscores (up to 48), and "python" is reserved.')
        _text(item['description'], 512, 'Tool description')
        try:
            tool_schema.schema(item['parameters'])
        except ValueError as exc:
            raise PluginError(f'Tool {item["name"]}: {exc}') from None
        if item['parameters'].get('type') != 'object':
            raise PluginError(f'Tool {item["name"]} parameters must be an object schema.')
        source = _file(files, item['handler'], f'Tool {item["name"]} handler', suffix='.py')
        if len(source.encode()) > LIMITS['handler_bytes']:
            raise PluginError(f'Tool {item["name"]} handler exceeds {LIMITS["handler_bytes"]} bytes.')
        if not re.search(r'^def run\(', source, re.M):
            raise PluginError(f'Tool {item["name"]} handler must define run(args).')
        try:
            compile(source, item['handler'], 'exec', dont_inherit=True)
        except (SyntaxError, ValueError):
            raise PluginError(f'Tool {item["name"]} handler is not valid Python.') from None
    try:
        tool_schema.tools([descriptor(item) for item in items])
    except ValueError as exc:
        raise PluginError(str(exc)) from None
    return items


def descriptor(tool):
    return {'type': 'function', 'function': {'name': tool['name'], 'description': tool['description'], 'parameters': tool['parameters']}}


def _recipes(contributes, files):
    from modelanvil.data.recipes import validate_recipe
    items = _items(contributes, 'recipes', {'id', 'name', 'description', 'recipe'})
    for item in items:
        if not isinstance(item['id'], str) or not ITEM_ID.fullmatch(item['id']):
            raise PluginError('Recipe ids use lowercase letters, digits, - and _.')
        _text(item['name'], 80, 'Recipe name')
        _text(item['description'], 280, 'Recipe description')
        raw = _file(files, item['recipe'], f'Recipe {item["id"]}', suffix='.json')
        try:
            validate_recipe(json.loads(raw))
        except (ValueError, TypeError, RecursionError) as exc:
            raise PluginError(f'Recipe {item["id"]} is not a valid recipe: {exc}') from None
    return items


def _metrics(contributes):
    from modelanvil.plugins.metrics import validate_spec
    items = _items(contributes, 'metrics', {'id', 'name', 'description', 'kind'}, {'options'})
    for item in items:
        if not isinstance(item['id'], str) or not ITEM_ID.fullmatch(item['id']):
            raise PluginError('Metric ids use lowercase letters, digits, - and _.')
        _text(item['name'], 80, 'Metric name')
        _text(item['description'], 280, 'Metric description')
        try:
            validate_spec(item['kind'], item.get('options', {}))
        except ValueError as exc:
            raise PluginError(f'Metric {item["id"]}: {exc}') from None
    return items


def _panels(contributes, files):
    items = _items(contributes, 'panels', {'id', 'title', 'placement', 'entry'}, {'height'})
    for item in items:
        if not isinstance(item['id'], str) or not ITEM_ID.fullmatch(item['id']):
            raise PluginError('Panel ids use lowercase letters, digits, - and _.')
        _text(item['title'], 80, 'Panel title')
        if item['placement'] not in PLACEMENTS:
            raise PluginError(f'Panel placement must be one of {", ".join(PLACEMENTS)}.')
        if 'height' in item and (type(item['height']) is not int or not 120 <= item['height'] <= 800):
            raise PluginError('Panel height must be 120–800 pixels.')
        _file(files, item['entry'], f'Panel {item["id"]} entry', suffix='.html')
    return items


def _training_presets(contributes):
    items = _items(contributes, 'training_presets', {'id', 'name', 'description', 'recipe', 'steps'},
                   {'learning_rate', 'validation_interval', 'seed', 'model_size', 'notes'})
    for item in items:
        if not isinstance(item['id'], str) or not ITEM_ID.fullmatch(item['id']):
            raise PluginError('Training preset ids use lowercase letters, digits, - and _.')
        _text(item['name'], 80, 'Training preset name')
        _text(item['description'], 280, 'Training preset description')
        _text(item.get('model_size'), 40, 'Model size', required=False)
        _text(item.get('notes'), 500, 'Training preset notes', required=False)
        if item['recipe'] not in TRAINING_RECIPES:
            raise PluginError(f'Training preset recipe must be one of {", ".join(TRAINING_RECIPES)}.')
        if type(item['steps']) is not int or not 1 <= item['steps'] <= 3000:
            raise PluginError('Training preset steps must be a whole number from 1 to 3000.')
        rate = item.get('learning_rate')
        if rate is not None and (type(rate) not in (int, float) or not 0 < rate <= 0.2):
            raise PluginError('Training preset learning_rate must be above 0 and at most 0.2.')
        for key, maximum in (('validation_interval', 3000), ('seed', 2147483647)):
            if key in item and (type(item[key]) is not int or not 0 <= item[key] <= maximum):
                raise PluginError(f'Training preset {key} must be a whole number from 0 to {maximum}.')
    return items


def validate(manifest, files):
    """Return the normalized manifest; raise PluginError with a person-readable reason."""
    if not isinstance(files, dict) or len(files) > LIMITS['files']:
        raise PluginError(f'A plugin has at most {LIMITS["files"]} files besides its manifest.')
    total = 0
    for path, text in files.items():
        if not isinstance(path, str) or not FILE_PATH.fullmatch(path) or '..' in path.split('/'):
            raise PluginError(f'File path {path!r} is not allowed. Use lowercase relative paths.')
        if not isinstance(text, str) or len(text.encode()) > LIMITS['file_bytes'] or '\x00' in text:
            raise PluginError(f'{path} must be UTF-8 text up to {LIMITS["file_bytes"] // 1024} KB.')
        total += len(text.encode())
    if total > LIMITS['plugin_bytes']:
        raise PluginError(f'A plugin is at most {LIMITS["plugin_bytes"] // 1024} KB of files.')
    if not isinstance(manifest, dict) or set(manifest) - TOP_FIELDS or REQUIRED - set(manifest):
        raise PluginError(f'The manifest needs {", ".join(sorted(REQUIRED))} and supports only {", ".join(sorted(TOP_FIELDS - REQUIRED))} besides.')
    if manifest['schema'] != SCHEMA:
        raise PluginError(f'Set "schema" to "{SCHEMA}".')
    if not isinstance(manifest['id'], str) or not PLUGIN_ID.fullmatch(manifest['id']):
        raise PluginError('Plugin ids are 2–48 lowercase letters, digits and hyphens, starting with a letter.')
    _text(manifest['name'], 80, 'Plugin name')
    if not isinstance(manifest['version'], str) or not VERSION.fullmatch(manifest['version']):
        raise PluginError('Use a MAJOR.MINOR.PATCH version such as 1.0.0.')
    _text(manifest['description'], 280, 'Plugin description')
    _text(manifest.get('author'), 80, 'Author', required=False)
    _text(manifest.get('license'), 64, 'License', required=False)
    if manifest.get('homepage') is not None and (not isinstance(manifest['homepage'], str) or len(manifest['homepage']) > 200
                                                  or not manifest['homepage'].startswith('https://')):
        raise PluginError('Homepage must be an https:// link up to 200 characters.')
    contributes = manifest['contributes']
    if not isinstance(contributes, dict) or set(contributes) - {'tools', 'recipes', 'metrics', 'panels', 'training_presets'}:
        raise PluginError('contributes supports tools, recipes, metrics, panels and training_presets.')
    tools, recipes, metrics, panels = _tools(contributes, files), _recipes(contributes, files), _metrics(contributes), _panels(contributes, files)
    presets = _training_presets(contributes)
    if not (tools or recipes or metrics or panels or presets):
        raise PluginError('A plugin must contribute at least one tool, recipe, metric, panel or training preset.')
    needed = {p for p, used in (('sandbox', tools), ('ui_panel', panels)) if used}
    permissions = manifest['permissions']
    if (not isinstance(permissions, list) or any(p not in PERMISSIONS for p in permissions)
            or len(set(permissions)) != len(permissions) or set(permissions) != needed):
        wanted = ', '.join(f'"{p}"' for p in sorted(needed)) or 'nothing'
        raise PluginError(f'Declare exactly the permissions this plugin uses: {wanted}.')
    referenced = {t['handler'] for t in tools} | {r['recipe'] for r in recipes} | {p['entry'] for p in panels}
    extra = sorted(set(files) - referenced - {'readme.md'})
    if extra:
        raise PluginError(f'Remove files the manifest does not use: {", ".join(extra)}.')
    return manifest


def review(manifest):
    """What a person approves when installing: each contribution and the boundary it runs in."""
    contributes = manifest['contributes']
    return {
        'tools': [{'name': t['name'], 'description': t['description'], 'parameters': t['parameters'],
                   'boundary': 'Offline Python sandbox (no network, 5 s, 128 MB), after the tool-call approval prompt'} for t in contributes.get('tools', [])],
        'recipes': [{'id': r['id'], 'name': r['name'], 'description': r['description'], 'boundary': 'Validated recipe graph; no code'} for r in contributes.get('recipes', [])],
        'metrics': [{'id': m['id'], 'name': m['name'], 'description': m['description'], 'kind': m['kind'], 'options': m.get('options', {}),
                     'boundary': 'Declarative scorer interpreted by ModelAnvil; no code'} for m in contributes.get('metrics', [])],
        'training_presets': [{k: t[k] for k in ('id', 'name', 'description', 'recipe', 'steps', 'learning_rate', 'validation_interval', 'seed', 'model_size', 'notes') if k in t}
                             | {'boundary': 'Training settings applied in Fine-tune; you review them before launch'} for t in contributes.get('training_presets', [])],
        'panels': [{'id': p['id'], 'title': p['title'], 'placement': p['placement'], 'height': p.get('height', 320),
                    'boundary': 'Sandboxed frame with no network, storage or access to your session'} for p in contributes.get('panels', [])],
        'permissions': manifest['permissions'],
    }


def load_directory(root):
    root = Path(root)
    files = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise PluginError('Plugins cannot contain links.')
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            if relative == MANIFEST:
                continue
            if len(files) >= LIMITS['files']:
                raise PluginError(f'A plugin has at most {LIMITS["files"]} files.')
            try:
                files[relative] = path.read_text(encoding='utf-8')
            except UnicodeDecodeError:
                raise PluginError(f'{relative} is not UTF-8 text.') from None
    manifest = _parse_manifest((root / MANIFEST).read_bytes() if (root / MANIFEST).is_file() else None)
    return validate(manifest, files), files


def _parse_manifest(raw):
    if raw is None:
        raise PluginError(f'The plugin needs a {MANIFEST} at its top level.')
    from modelanvil.runners.tool_schema import loads
    try:
        return loads(raw.decode('utf-8'))
    except (ValueError, UnicodeDecodeError):
        raise PluginError(f'{MANIFEST} is not valid JSON with unique keys.') from None


def load_zip(data):
    """Read an uploaded .zip without extracting it to disk."""
    if not isinstance(data, (bytes, bytearray)) or not 0 < len(data) <= LIMITS['zip_bytes']:
        raise PluginError(f'Upload a .zip of at most {LIMITS["zip_bytes"] // 1024} KB.')
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        entries = [e for e in archive.infolist() if not e.is_dir()]
    except (zipfile.BadZipFile, ValueError):
        raise PluginError('The upload is not a readable .zip file.') from None
    if not entries or len(entries) > LIMITS['files'] + 1:
        raise PluginError(f'A plugin .zip holds 1–{LIMITS["files"]} files and its manifest.')
    names = [e.filename for e in entries]
    # Accept either files at the top level or one wrapping folder.
    prefix = ''
    if MANIFEST not in names:
        tops = {n.split('/', 1)[0] for n in names}
        if len(tops) == 1 and f'{next(iter(tops))}/{MANIFEST}' in names:
            prefix = next(iter(tops)) + '/'
    files, manifest_raw, total = {}, None, 0
    for entry in entries:
        mode = entry.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise PluginError('Plugins cannot contain links.')
        name = entry.filename
        if not name.startswith(prefix) or name.startswith('/') or '\\' in name or '..' in PurePosixPath(name).parts:
            raise PluginError(f'{name} has a path that is not allowed.')
        if entry.file_size > LIMITS['file_bytes']:
            raise PluginError(f'{name} is larger than {LIMITS["file_bytes"] // 1024} KB.')
        total += entry.file_size
        if total > LIMITS['plugin_bytes']:
            raise PluginError(f'A plugin is at most {LIMITS["plugin_bytes"] // 1024} KB of files.')
        with archive.open(entry) as stream:
            raw = stream.read(LIMITS['file_bytes'] + 1)
        if len(raw) > LIMITS['file_bytes']:
            raise PluginError(f'{name} is larger than {LIMITS["file_bytes"] // 1024} KB.')
        relative = name[len(prefix):]
        if relative == MANIFEST:
            manifest_raw = raw
            continue
        try:
            files[relative] = raw.decode('utf-8')
        except UnicodeDecodeError:
            raise PluginError(f'{relative} is not UTF-8 text.') from None
    manifest = _parse_manifest(manifest_raw)
    return validate(manifest, files), files


def bundled():
    """Examples shipped with ModelAnvil under plugins/. Invalid folders are skipped."""
    catalog = {}
    if not BUNDLED_ROOT.is_dir():
        return catalog
    for folder in sorted(BUNDLED_ROOT.iterdir()):
        if folder.is_dir() and not folder.name.startswith('_') and (folder / MANIFEST).is_file():
            try:
                manifest, files = load_directory(folder)
            except (PluginError, OSError):
                continue
            catalog[manifest['id']] = (manifest, files)
    return catalog


def pack(manifest, files):
    """A .zip of one plugin, in the layout `load_zip` and the Plugins page accept."""
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(MANIFEST, json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
        for path in sorted(files):
            archive.writestr(path, files[path])
    return raw.getvalue()
