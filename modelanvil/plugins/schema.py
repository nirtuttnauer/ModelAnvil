"""JSON Schema for modelanvil-plugin.json, built from the validator's own limits.

Editors use it for completion and inline errors. The server still runs `manifest.validate`, which
checks what a schema cannot: handler code, recipe graphs and that referenced files exist.
Regenerate docs/plugin-manifest.schema.json with `manage.py plugin schema -o docs/plugin-manifest.schema.json`.
"""
from modelanvil.plugins import manifest as bundle
from modelanvil.plugins.metrics import KINDS

URL = 'https://raw.githubusercontent.com/nirtuttnauer/ModelAnvil/main/docs/plugin-manifest.schema.json'


def _id(pattern):
    return {'type': 'string', 'pattern': pattern.pattern}


def _text(limit):
    return {'type': 'string', 'minLength': 1, 'maxLength': limit}


def _file(suffix):
    return {'type': 'string', 'pattern': bundle.FILE_PATH.pattern[:-1] + r'\.' + suffix.lstrip('.') + '$'}


def _list(key, item):
    return {'type': 'array', 'maxItems': bundle.LIMITS[key], 'items': item}


def _object(properties, required):
    return {'type': 'object', 'additionalProperties': False, 'required': sorted(required), 'properties': properties}


def _metric(kind, options):
    fraction = {'type': 'number', 'minimum': 0, 'maximum': 1}
    types = {'threshold': fraction, 'separator': {'type': 'string', 'minLength': 1, 'maxLength': 4},
             'keys': {'type': 'array', 'minItems': 1, 'maxItems': 16, 'items': {'type': 'string', 'minLength': 1, 'maxLength': 64}},
             'min_words': {'type': 'integer', 'minimum': 0, 'maximum': 100000}, 'max_words': {'type': 'integer', 'minimum': 0, 'maximum': 100000}}
    return {'if': {'properties': {'kind': {'const': kind}}},
            'then': {'properties': {'options': _object({key: types.get(key, {'type': 'boolean'}) for key in sorted(options)}, ())}}}


def build():
    tool = _object({'name': {'type': 'string', 'pattern': r'^[A-Za-z][A-Za-z0-9_]{0,47}$', 'not': {'const': 'python'}},
                    'description': _text(512),
                    'parameters': {'type': 'object', 'required': ['type'], 'properties': {'type': {'const': 'object'}},
                                   'description': 'JSON Schema for the arguments. The model sees it; the server checks calls against it.'},
                    'handler': {**_file('.py'), 'description': f'Python file defining run(args); at most {bundle.LIMITS["handler_bytes"]} bytes.'}},
                   {'name', 'description', 'parameters', 'handler'})
    recipe = _object({'id': _id(bundle.ITEM_ID), 'name': _text(80), 'description': _text(280),
                      'recipe': {**_file('.json'), 'description': 'A modelanvil.recipe.v1 graph, as exported from the Recipes page.'}},
                     {'id', 'name', 'description', 'recipe'})
    metric = {**_object({'id': _id(bundle.ITEM_ID), 'name': _text(80), 'description': _text(280),
                         'kind': {'enum': sorted(KINDS)}, 'options': {'type': 'object'}},
                        {'id', 'name', 'description', 'kind'}),
              'allOf': [_metric(kind, options) for kind, options in sorted(KINDS.items())]}
    preset = _object({'id': _id(bundle.ITEM_ID), 'name': _text(80), 'description': _text(280),
                      'recipe': {'enum': list(bundle.TRAINING_RECIPES)},
                      'steps': {'type': 'integer', 'minimum': 1, 'maximum': 3000},
                      'learning_rate': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 0.2},
                      'validation_interval': {'type': 'integer', 'minimum': 0, 'maximum': 1000},
                      'seed': {'type': 'integer', 'minimum': 0, 'maximum': 2147483647},
                      'model_size': _text(40), 'notes': _text(500)},
                     {'id', 'name', 'description', 'recipe', 'steps'})
    panel = _object({'id': _id(bundle.ITEM_ID), 'title': _text(80), 'placement': {'enum': list(bundle.PLACEMENTS)},
                     'entry': {**_file('.html'), 'description': 'Self-contained HTML. Runs in a sandboxed frame with no network.'},
                     'height': {'type': 'integer', 'minimum': 120, 'maximum': 800}},
                    {'id', 'title', 'placement', 'entry'})
    return {
        '$schema': 'https://json-schema.org/draft/2020-12/schema',
        '$id': URL,
        'title': 'ModelAnvil plugin manifest',
        'description': f'{bundle.MANIFEST} at the root of a plugin folder or .zip. See docs/plugins.md.',
        **_object({
            '$schema': {'type': 'string'},
            'schema': {'const': bundle.SCHEMA},
            'id': _id(bundle.PLUGIN_ID), 'name': _text(80),
            'version': {'type': 'string', 'pattern': bundle.VERSION.pattern, 'description': 'MAJOR.MINOR.PATCH'},
            'description': _text(280), 'author': _text(80),
            'license': _text(64), 'homepage': {'type': 'string', 'maxLength': 200, 'pattern': '^https://'},
            'permissions': {'type': 'array', 'uniqueItems': True, 'items': {'enum': list(bundle.PERMISSIONS)},
                            'description': 'Exactly what the plugin uses: "sandbox" if it has tools, "ui_panel" if it has panels.'},
            'contributes': {**_object({'tools': _list('tools', tool), 'recipes': _list('recipes', recipe), 'metrics': _list('metrics', metric),
                                       'training_presets': _list('training_presets', preset), 'panels': _list('panels', panel)}, ()),
                            'minProperties': 1},
        }, bundle.REQUIRED),
    }
