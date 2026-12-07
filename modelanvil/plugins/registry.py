"""Look up enabled plugin contributions for a project and run plugin tools in the sandbox."""
import json

from django.db import transaction

from modelanvil.plugins import manifest as bundle
from modelanvil.plugins.models import InstalledPlugin

TOOL_KIND = 'plugin'
RESULT_BYTES = 12000
WRAPPER = '''import json as _json
ARGS = _json.loads({args!r})
{source}

_value = run(ARGS)
_raw = _json.dumps({{"result": _value}}, allow_nan=False)
print(_raw)
'''


def rows(tenant, project):
    return InstalledPlugin.all_objects.filter(tenant_id=tenant, project_id=project)


def get(tenant, project, plugin_id, *, enabled=None):
    row = rows(tenant, project).filter(plugin_id=plugin_id).first()
    if row is None or enabled is not None and row.enabled != enabled:
        raise ValueError(f'The plugin {plugin_id} is not installed and enabled in this project.')
    return row


def public(row):
    return {'id': row.plugin_id, 'name': row.name, 'version': row.version, 'description': row.manifest['description'],
            'author': row.manifest.get('author', ''), 'license': row.manifest.get('license', ''), 'homepage': row.manifest.get('homepage', ''),
            'enabled': row.enabled, 'source': row.source, 'digest': row.digest, 'installed_at': row.created_at, 'updated_at': row.updated_at,
            'review': bundle.review(row.manifest)}


@transaction.atomic
def install(tenant, project, manifest, files, *, source, principal):
    manifest = bundle.validate(manifest, files)
    values = {'name': manifest['name'], 'version': manifest['version'], 'manifest': manifest, 'files': files,
              'digest': bundle.digest(manifest, files), 'source': source, 'installed_by': str(principal), 'enabled': True}
    row, created = InstalledPlugin.all_objects.select_for_update().get_or_create(
        tenant_id=tenant, project_id=project, plugin_id=manifest['id'], defaults=values)
    if not created:
        for key, value in values.items():
            setattr(row, key, value)
        row.save()
    return row, created


def contributions(tenant, project):
    """Everything enabled plugins add to this project, in the shapes the pages use."""
    result = {'tools': [], 'recipes': [], 'metrics': [], 'panels': [], 'training_presets': []}
    for row in rows(tenant, project).filter(enabled=True):
        owner = {'plugin': row.plugin_id, 'plugin_name': row.name, 'version': row.version}
        contributes = row.manifest['contributes']
        for tool in contributes.get('tools', []):
            result['tools'].append({**owner, 'name': tool['name'], 'description': tool['description'], 'parameters': tool['parameters']})
        for recipe in contributes.get('recipes', []):
            result['recipes'].append({**owner, 'id': recipe['id'], 'name': recipe['name'], 'description': recipe['description'],
                                      'recipe': json.loads(row.files[recipe['recipe']])})
        for metric in contributes.get('metrics', []):
            result['metrics'].append({**owner, 'id': metric['id'], 'name': metric['name'], 'description': metric['description'],
                                      'kind': metric['kind'], 'options': metric.get('options', {})})
        for preset in contributes.get('training_presets', []):
            result['training_presets'].append({**owner, **preset})
        for panel in contributes.get('panels', []):
            result['panels'].append({**owner, 'id': panel['id'], 'title': panel['title'], 'placement': panel['placement'],
                                     'height': panel.get('height', 320)})
    return result


def panel_html(row, panel_id):
    for panel in row.manifest['contributes'].get('panels', []):
        if panel['id'] == panel_id:
            return panel, row.files[panel['entry']]
    raise ValueError('This plugin has no such panel.')


# Tools -----------------------------------------------------------------------

def tool(row, name):
    for item in row.manifest['contributes'].get('tools', []):
        if item['name'] == name:
            return item
    raise ValueError(f'The plugin {row.plugin_id} has no tool named {name}.')


def parse_selection(value):
    """`plugin-id/tool_name` -> (plugin_id, tool_name)."""
    if not isinstance(value, str) or value.count('/') != 1:
        raise ValueError('Select plugin tools as plugin-id/tool_name.')
    plugin_id, name = value.split('/')
    return plugin_id, name


def catalog(tenant, project, selections):
    """Offered descriptors and frozen bindings for the selected plugin tools."""
    if not isinstance(selections, list) or len(selections) > 8 or len(set(selections)) != len(selections):
        raise ValueError('Select at most 8 distinct plugin tools.')
    offered, bindings, pins = [], {}, {}
    for selection in selections:
        plugin_id, name = parse_selection(selection)
        row = get(tenant, project, plugin_id, enabled=True)
        item = tool(row, name)
        if name in bindings:
            raise ValueError('Selected plugin tool names conflict; select a distinct allowlist.')
        offered.append(bundle.descriptor(item))
        bindings[name] = {'kind': TOOL_KIND, 'plugin': plugin_id, 'version': row.version, 'digest': row.digest}
        pins[plugin_id] = {'version': row.version, 'digest': row.digest}
    return offered, bindings, pins


def content_digest(row):
    """Recomputed from the stored content, so an edited row can never pass as its frozen digest."""
    return bundle.digest(row.manifest, row.files)


def verify_pins(tenant, project, pins):
    for plugin_id, pin in pins.items():
        row = rows(tenant, project).filter(plugin_id=plugin_id, enabled=True).first()
        if row is None or row.digest != pin['digest'] or content_digest(row) != pin['digest']:
            raise ValueError('A plugin used by this run was disabled, removed or changed.')


def wrap(source, arguments):
    from modelanvil.runners import tool_sandbox
    code = WRAPPER.format(args=json.dumps(arguments, allow_nan=False, ensure_ascii=False), source=source)
    if len(code.encode()) > tool_sandbox.LIMITS['source_bytes']:
        raise ValueError('The plugin tool handler and its arguments exceed the sandbox source bound.')
    return code


def interpret(result):
    """(okay, model-visible content) from a sandbox report for a plugin handler."""
    okay = result.get('status') == 'completed' and result.get('exit_code') == 0 and result.get('container_removed') is True
    value = None
    if okay:
        lines = [line for line in (result.get('stdout') or '').splitlines() if line.strip()]
        try:
            parsed = json.loads(lines[-1]) if lines else None
        except (ValueError, RecursionError):
            parsed = None
        okay = isinstance(parsed, dict) and set(parsed) == {'result'}
        value = parsed['result'] if okay else None
    if okay:
        content = json.dumps(value, allow_nan=False, ensure_ascii=False)
        if len(content.encode()) > RESULT_BYTES:
            okay, content = False, json.dumps({'error': 'The plugin tool returned more than 12 KB.'})
    else:
        content = json.dumps({k: result.get(k) for k in ('status', 'stderr', 'exit_code')}, allow_nan=False)
    return bool(okay), content


def run_tool(tenant, project, binding, name, arguments, **kwargs):
    """Run one plugin tool in the offline sandbox after re-checking its frozen digest."""
    from modelanvil.runners import tool_sandbox
    row = get(tenant, project, binding['plugin'], enabled=True)
    if row.digest != binding['digest'] or content_digest(row) != binding['digest']:
        raise ValueError('The plugin changed after this run started; start a new run.')
    item = tool(row, name)
    code = wrap(row.files[item['handler']], arguments)
    return tool_sandbox.run(code, seconds=5, **kwargs)


def freeze_metric(tenant, project, plugin_id, metric_id):
    """The scorer_config an evaluation suite stores. Scores read only this frozen copy."""
    row = get(tenant, project, plugin_id, enabled=True)
    for metric in row.manifest['contributes'].get('metrics', []):
        if metric['id'] == metric_id:
            return {'plugin': plugin_id, 'plugin_version': row.version, 'plugin_digest': row.digest,
                    'metric': {'id': metric['id'], 'name': metric['name'], 'kind': metric['kind'], 'options': metric.get('options', {})}}
    raise ValueError(f'The plugin {plugin_id} has no metric {metric_id}.')
