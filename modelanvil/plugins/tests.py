"""Plugins: manifest validation, safe installs, contributions, sandboxed tools, approvals and frozen metrics."""
import copy
import io
import json
import subprocess
import sys
import zipfile
from unittest.mock import patch

from django.test import TestCase
from rest_framework.test import APIClient

from modelanvil.core.models import AuditEvent, ProjectPrivacyPolicy
from modelanvil.core.tenancy import set_active_project, set_active_tenant
from modelanvil.identity.models import generate_api_key
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant
from modelanvil.plugins import manifest as bundle
from modelanvil.plugins import metrics, registry
from modelanvil.plugins.models import InstalledPlugin
from modelanvil.runners import tool_jobs, tool_runtime as runtime
from modelanvil.runners.eval_executor import default_eval_scorer, validate_local_suite
from modelanvil.runners.test_tool_jobs import ToolRecoveryTests

BUNDLED = {'text-toolkit', 'qa-metrics', 'prompt-workbench', 'dataset-hygiene', 'calculator', 'answer-style', 'slm-presets', 'llm-presets', 'training-planner'}


def example(plugin_id):
    return copy.deepcopy(bundle.bundled()[plugin_id])


def zipped(manifest, files, *, prefix='', extra=()):
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, 'w') as archive:
        archive.writestr(prefix + bundle.MANIFEST, json.dumps(manifest))
        for path, text in files.items():
            archive.writestr(prefix + path, text)
        for name, text in extra:
            archive.writestr(name, text)
    return raw.getvalue()


def sandbox_stand_in(code, *, seconds=5, **_kwargs):
    """Run wrapped plugin source in an isolated local interpreter, shaped like a sandbox report."""
    done = subprocess.run([sys.executable, '-I', '-S', '-B', '-'], input=code.encode(), capture_output=True, timeout=seconds + 5)
    return {'schema_version': 'modelanvil.python-sandbox.v1', 'status': 'completed' if done.returncode == 0 else 'code_error',
            'stdout': done.stdout.decode(), 'stderr': done.stderr.decode()[-2000:], 'exit_code': done.returncode,
            'container_removed': True, 'isolation': {'network': 'none'}, 'wall_seconds': 0.1}


class ManifestTests(TestCase):
    def test_bundled_examples_are_valid_and_cover_every_contribution_type(self):
        catalog = bundle.bundled()
        self.assertEqual(set(catalog), BUNDLED)
        kinds = {kind for manifest, _ in catalog.values() for kind, items in manifest['contributes'].items() if items}
        self.assertEqual(kinds, {'tools', 'recipes', 'metrics', 'panels', 'training_presets'})
        self.assertNotIn('_template', catalog)
        bundle.load_directory(bundle.BUNDLED_ROOT / '_template')

    def test_bundled_tools_answer_their_sample_calls(self):
        calls = [('calculator', 'calculate', {'expression': '(2 + 4) * 3'}, 18),
                 ('calculator', 'convert_units', {'value': 1, 'from_unit': 'km', 'to_unit': 'm'}, 1000),
                 ('dataset-hygiene', 'find_pii', {'text': 'Mail ana@example.com or call +1 415 555 0100.'}, 'EMAIL'),
                 ('dataset-hygiene', 'find_duplicates', {'lines': ['Hello there', 'hello there!', 'Other']}, 'Hello there')]
        for plugin_id, name, arguments, expected in calls:
            manifest, files = example(plugin_id)
            item = next(t for t in manifest['contributes']['tools'] if t['name'] == name)
            okay, content = registry.interpret(sandbox_stand_in(registry.wrap(files[item['handler']], arguments)))
            self.assertTrue(okay, (name, content))
            self.assertIn(str(expected), content, name)
            if name == 'find_pii':
                self.assertNotIn('ana@example.com', json.loads(content)['redacted'])

    def test_training_presets_are_bounded_and_need_no_permission(self):
        manifest, files = example('slm-presets')
        self.assertEqual(manifest['permissions'], [])
        bundle.validate(copy.deepcopy(manifest), files)
        for change, reason in (({'recipe': 'magic'}, 'recipe must be one of'), ({'steps': 0}, 'steps'), ({'steps': 2.5}, 'steps'),
                               ({'learning_rate': 1}, 'learning_rate'), ({'seed': -1}, 'seed'), ({'gpu': 'a100'}, 'needs exactly')):
            broken = copy.deepcopy(manifest)
            broken['contributes']['training_presets'][0].update(change)
            with self.assertRaisesRegex(bundle.PluginError, reason):
                bundle.validate(broken, files)
        self.assertEqual(bundle.review(manifest)['training_presets'][0]['recipe'],
                         manifest['contributes']['training_presets'][0]['recipe'])

    def test_published_json_schema_matches_the_validator_and_accepts_the_examples(self):
        import jsonschema
        from modelanvil.plugins.schema import build
        published = json.loads((bundle.BUNDLED_ROOT.parent / 'docs' / 'plugin-manifest.schema.json').read_text())
        self.assertEqual(published, json.loads(json.dumps(build())), 'Run manage.py plugin schema -o docs/plugin-manifest.schema.json')
        validator = jsonschema.Draft202012Validator(published)
        for plugin_id, (manifest, _) in bundle.bundled().items():
            self.assertEqual([e.message for e in validator.iter_errors(manifest)], [], plugin_id)
        broken = example('qa-metrics')[0]
        broken['contributes']['metrics'][0]['kind'] = 'vibes'
        self.assertTrue(list(validator.iter_errors(broken)))

    def test_permissions_must_match_contributions_exactly(self):
        manifest, files = example('text-toolkit')
        manifest['permissions'] = []
        with self.assertRaisesRegex(bundle.PluginError, '"sandbox"'):
            bundle.validate(manifest, files)
        manifest['permissions'] = ['sandbox', 'ui_panel']
        with self.assertRaisesRegex(bundle.PluginError, 'exactly the permissions'):
            bundle.validate(manifest, files)
        manifest['permissions'] = ['network']
        with self.assertRaises(bundle.PluginError):
            bundle.validate(manifest, files)

    def test_tools_reuse_the_bounded_mcp_schema_subset(self):
        manifest, files = example('text-toolkit')
        manifest['contributes']['tools'][0]['parameters']['additionalProperties'] = True
        with self.assertRaisesRegex(bundle.PluginError, 'additional properties'):
            bundle.validate(manifest, files)
        manifest, files = example('text-toolkit')
        manifest['contributes']['tools'][0]['name'] = 'python'
        with self.assertRaisesRegex(bundle.PluginError, 'reserved'):
            bundle.validate(manifest, files)

    def test_handlers_are_bounded_python_with_run(self):
        manifest, files = example('text-toolkit')
        files['tools/count_words.py'] = 'def main(args):\n    return 1\n'
        with self.assertRaisesRegex(bundle.PluginError, r'run\(args\)'):
            bundle.validate(manifest, files)
        files['tools/count_words.py'] = 'def run(args):\n    return (\n'
        with self.assertRaisesRegex(bundle.PluginError, 'not valid Python'):
            bundle.validate(manifest, files)
        files['tools/count_words.py'] = 'def run(args):\n    return 1\n' + '#' * 5000
        with self.assertRaisesRegex(bundle.PluginError, '4096 bytes'):
            bundle.validate(manifest, files)

    def test_recipes_go_through_the_recipe_validator(self):
        manifest, files = example('text-toolkit')
        files['recipes/clean-support-notes.json'] = json.dumps({'schema': 'modelanvil.recipe.v1', 'name': 'x', 'steps': []})
        with self.assertRaisesRegex(bundle.PluginError, 'not a valid recipe'):
            bundle.validate(manifest, files)

    def test_metrics_are_a_closed_declarative_set(self):
        manifest, files = example('qa-metrics')
        manifest['contributes']['metrics'][0]['kind'] = 'python'
        with self.assertRaisesRegex(bundle.PluginError, 'metric kind'):
            bundle.validate(manifest, files)
        manifest, files = example('qa-metrics')
        manifest['contributes']['metrics'][1]['options'] = {'threshold': 2}
        with self.assertRaisesRegex(bundle.PluginError, 'threshold'):
            bundle.validate(manifest, files)

    def test_unused_files_and_unsafe_paths_are_refused(self):
        manifest, files = example('qa-metrics')
        with self.assertRaisesRegex(bundle.PluginError, 'does not use'):
            bundle.validate(manifest, {**files, 'panels/other.html': '<p>'})
        with self.assertRaisesRegex(bundle.PluginError, 'not allowed'):
            bundle.validate(manifest, {**files, '../escape.html': '<p>'})
        self.assertTrue(bundle.validate(manifest, {**files, 'readme.md': '# QA'}))

    def test_zip_upload_reads_in_memory_and_refuses_traversal_and_links(self):
        manifest, files = example('qa-metrics')
        loaded, loaded_files = bundle.load_zip(zipped(manifest, files, prefix='qa-metrics/'))
        self.assertEqual((loaded['id'], loaded_files), ('qa-metrics', files))
        with self.assertRaisesRegex(bundle.PluginError, 'not allowed'):
            bundle.load_zip(zipped(manifest, files, extra=[('../evil.py', 'x')]))
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, 'w') as archive:
            archive.writestr(bundle.MANIFEST, json.dumps(manifest))
            link = zipfile.ZipInfo('panels/playground.html')
            link.external_attr = (0o120777 << 16)
            archive.writestr(link, '/etc/passwd')
        with self.assertRaisesRegex(bundle.PluginError, 'links'):
            bundle.load_zip(raw.getvalue())
        with self.assertRaisesRegex(bundle.PluginError, 'readable'):
            bundle.load_zip(b'not a zip')
        with self.assertRaisesRegex(bundle.PluginError, 'needs a modelanvil-plugin.json'):
            bundle.load_zip(zipped(manifest, files, prefix='a/', extra=[('b/x.txt', 'x')]))


class MetricTests(TestCase):
    def test_kinds_score_like_their_documentation(self):
        lenient = {'kind': 'normalized_match', 'options': {}}
        self.assertEqual(metrics.score('The  Paris!', 'paris', lenient), (1.0, True))
        f1 = {'kind': 'token_f1', 'options': {'threshold': 0.6}}
        value, passed = metrics.score('Paris France', 'The Eiffel Tower is in Paris France', f1)
        self.assertAlmostEqual(value, 0.5, places=5)  # 'the' is dropped: 2 of 6 words recalled
        self.assertFalse(passed)
        coverage = {'kind': 'keyword_coverage', 'options': {'threshold': 0.75}}
        self.assertEqual(metrics.score('Use LoRA with rank 8 on a GPU', 'lora, rank, gpu, qlora', coverage), (0.75, True))
        self.assertEqual(metrics.score('nothing', 'a, b', coverage), (0.0, False))
        fields = {'kind': 'json_match', 'options': {}}
        self.assertEqual(metrics.score('{"city": "Paris", "extra": 1}', '{"city": "Paris"}', fields), (1.0, True))
        self.assertEqual(metrics.score('Paris', '{"city": "Paris"}', fields), (0.0, False))
        length = {'kind': 'length_between', 'options': {'min_words': 2, 'max_words': 3}}
        self.assertEqual(metrics.score('one two', '', length), (1.0, True))
        self.assertEqual(metrics.score('one', '', length), (0.0, False))

    def test_suites_store_a_frozen_metric_and_score_without_the_plugin(self):
        config = {'plugin': 'qa-metrics', 'plugin_version': '1.0.0', 'plugin_digest': 'a' * 64,
                  'metric': {'id': 'token_f1', 'name': 'Token F1', 'kind': 'token_f1', 'options': {'threshold': 0.5}}}
        cases = [{'case_id': '1', 'input_prompt': 'Where?', 'expected_output': 'in Paris', 'source_group_id': 'g'}]
        validate_local_suite(cases, 'plugin_metric', config, require_source_groups=True)
        self.assertEqual(default_eval_scorer('Paris', 'in Paris', 'plugin_metric', config), (0.666667, True))
        with self.assertRaisesRegex(ValueError, 'plugin metric'):
            validate_local_suite(cases, 'plugin_metric', {'plugin': 'qa-metrics', 'metric': 'token_f1'})
        with self.assertRaisesRegex(ValueError, 'metric kind'):
            validate_local_suite(cases, 'plugin_metric', {**config, 'metric': {**config['metric'], 'kind': 'eval'}})


class PluginApiTests(TestCase):
    def setUp(self):
        self.tenant = Tenant.objects.create(slug='plugins', name='Plugins')
        set_active_tenant(self.tenant.pk)
        self.addCleanup(set_active_tenant, None)
        team = Team.objects.create(tenant_id=self.tenant.pk, name='team', slug='team')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, name='one', slug='one')
        self.other = Project.objects.create(tenant_id=self.tenant.pk, team=team, name='two', slug='two')
        set_active_project(self.project.pk)
        self.addCleanup(set_active_project, None)
        self.admin = self.client_for(Role.ADMIN)
        self.viewer = self.client_for(Role.VIEWER)

    def client_for(self, role, project=None):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=project or self.project, name=f'{role}-{project}', role=role, secret_hash=hashed)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
        return client

    def install(self, plugin_id, client=None):
        return (client or self.admin).post('/api/v1/plugins/install/', {'bundled': plugin_id}, format='json')

    def test_admins_install_review_toggle_and_uninstall_with_audit(self):
        listing = self.viewer.get('/api/v1/plugins/').json()
        self.assertEqual({p['id'] for p in listing['catalog']}, BUNDLED)
        self.assertFalse(listing['can_manage'])
        self.assertEqual(self.install('qa-metrics', self.viewer).status_code, 403)
        response = self.install('qa-metrics')
        self.assertEqual(response.status_code, 201, response.content)
        self.assertEqual(response.json()['review']['permissions'], ['ui_panel'])
        self.assertIn('no network', response.json()['review']['panels'][0]['boundary'])
        self.assertEqual(self.install('qa-metrics').status_code, 200)
        self.assertEqual(next(p for p in self.admin.get('/api/v1/plugins/').json()['catalog'] if p['id'] == 'qa-metrics')['installed_version'], '1.0.0')
        self.assertEqual(self.admin.post('/api/v1/plugins/qa-metrics/disable/').json()['enabled'], False)
        self.assertEqual(self.admin.get('/api/v1/plugins/contributions/').json()['metrics'], [])
        self.admin.post('/api/v1/plugins/qa-metrics/enable/')
        self.assertEqual(len(self.admin.get('/api/v1/plugins/contributions/').json()['metrics']), 4)
        self.assertEqual(self.admin.post('/api/v1/plugins/qa-metrics/uninstall/').status_code, 204)
        self.assertFalse(InstalledPlugin.all_objects.exists())
        actions = list(AuditEvent.objects.filter(resource_type='plugin').values_list('action', flat=True))
        self.assertEqual(sorted(actions), sorted(['install', 'upgrade', 'disable', 'enable', 'uninstall']))

    def test_upload_installs_a_zip_and_reports_why_a_bad_one_fails(self):
        manifest, files = example('prompt-workbench')
        upload = io.BytesIO(zipped(manifest, files))
        upload.name = 'prompt-workbench.zip'
        response = self.admin.post('/api/v1/plugins/install/', {'file': upload}, format='multipart')
        self.assertEqual(response.status_code, 201, response.content)
        self.assertEqual(InstalledPlugin.all_objects.get().source, 'upload')
        manifest['permissions'] = []
        bad = io.BytesIO(zipped(manifest, files))
        bad.name = 'bad.zip'
        response = self.admin.post('/api/v1/plugins/install/', {'file': bad}, format='multipart')
        self.assertEqual(response.status_code, 400)
        self.assertIn('ui_panel', json.dumps(response.json()))

    def test_plugins_are_scoped_to_their_project(self):
        self.install('qa-metrics')
        other = self.client_for(Role.ADMIN, self.other)
        self.assertEqual(other.get('/api/v1/plugins/').json()['installed'], [])
        self.assertEqual(other.get('/api/v1/plugins/contributions/').json()['metrics'], [])
        self.assertEqual(other.post('/api/v1/plugins/qa-metrics/disable/').status_code, 404)

    def test_contributions_and_panels_serve_enabled_content_with_a_strict_policy(self):
        self.install('prompt-workbench')
        contributed = self.viewer.get('/api/v1/plugins/contributions/').json()
        self.assertEqual(contributed['recipes'][0]['recipe']['schema'], 'modelanvil.recipe.v1')
        self.assertEqual(contributed['panels'][0]['placement'], 'overview')
        panel = self.viewer.get('/api/v1/plugins/prompt-workbench/panels/context-budget/').json()
        self.assertIn("default-src 'none'", panel['csp'])
        self.assertIn('Context budget', panel['html'])
        self.assertEqual(self.viewer.get('/api/v1/plugins/prompt-workbench/panels/missing/').status_code, 404)
        self.admin.post('/api/v1/plugins/prompt-workbench/disable/')
        self.assertEqual(self.viewer.get('/api/v1/plugins/prompt-workbench/panels/context-budget/').status_code, 404)

    def test_evaluation_suites_freeze_a_selected_plugin_metric(self):
        self.install('qa-metrics')
        engineer = self.client_for(Role.ENGINEER)
        cases = [{'case_id': '1', 'input_prompt': 'Capital of France?', 'expected_output': 'Paris', 'source_group_id': 'g1'}]
        response = engineer.post('/api/v1/evaluation-suites/register-cpu/', {'name': 'qa', 'protected_role': 'development', 'cases': cases,
                                 'scorer_type': 'plugin_metric', 'scorer_config': {'plugin': 'qa-metrics', 'metric': 'token_f1'}}, format='json')
        self.assertEqual(response.status_code, 201, response.content)
        frozen = response.json()['scorer_config']
        self.assertEqual(frozen['metric']['kind'], 'token_f1')
        self.assertEqual(frozen['plugin_digest'], InstalledPlugin.all_objects.get().digest)
        self.admin.post('/api/v1/plugins/qa-metrics/uninstall/')
        self.assertEqual(default_eval_scorer('paris', 'Paris', 'plugin_metric', frozen), (1.0, True))

    def test_tool_test_runs_the_handler_in_the_sandbox_only_with_code_execution(self):
        self.install('text-toolkit')
        url = '/api/v1/plugins/text-toolkit/tools/count_words/test/'
        refused = self.admin.post(url, {'arguments': {'text': 'one two'}}, format='json')
        self.assertIn('code execution', json.dumps(refused.json()))
        ProjectPrivacyPolicy.all_objects.create(tenant_id=self.tenant.pk, project=self.project, code_execution=True)
        self.assertEqual(self.admin.post(url, {'arguments': {'nope': 1}}, format='json').status_code, 400)
        with patch('modelanvil.runners.tool_sandbox.run', side_effect=sandbox_stand_in) as run:
            response = self.admin.post(url, {'arguments': {'text': 'Plugins add tools. Tools run offline.'}}, format='json')
        self.assertTrue(response.json()['successful'], response.json())
        self.assertEqual(json.loads(response.json()['content'])['words'], 6)
        self.assertIn('import json as _json', run.call_args.args[0])


    def test_install_all_and_the_starter_download(self):
        self.assertEqual(self.viewer.post('/api/v1/plugins/install-all/').status_code, 403)
        response = self.admin.post('/api/v1/plugins/install-all/')
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual({p['id'] for p in response.json()['installed']}, BUNDLED)
        self.assertEqual(AuditEvent.all_objects.filter(action='install', resource_type='plugin').count(), len(BUNDLED))
        presets = self.admin.get('/api/v1/plugins/contributions/').json()['training_presets']
        self.assertTrue({'tiny-chat-sft', 'llm-qlora'} <= {p['id'] for p in presets})
        self.assertEqual(self.admin.post('/api/v1/plugins/install-all/').status_code, 200)
        self.assertEqual(InstalledPlugin.all_objects.filter(project=self.project).count(), len(BUNDLED))
        starter = self.viewer.get('/api/v1/plugins/starter/')
        self.assertEqual(starter.status_code, 200)
        self.assertEqual(starter['Content-Type'], 'application/zip')
        manifest, files = bundle.load_zip(starter.content)
        self.assertEqual(manifest['id'], 'my-plugin')
        self.assertEqual({k for k, v in manifest['contributes'].items() if v}, {'tools', 'recipes', 'metrics', 'panels', 'training_presets'})
        upload = io.BytesIO(starter.content)
        upload.name = 'starter.zip'
        self.assertEqual(self.admin.post('/api/v1/plugins/install/', {'file': upload}, format='multipart').status_code, 201)


class PluginCommandTests(TestCase):
    """manage.py plugin: the authoring kit."""

    def call(self, *args):
        from django.core.management import call_command
        out = io.StringIO()
        call_command('plugin', *args, stdout=out)
        return out.getvalue()

    def test_new_validate_test_tool_and_pack(self):
        import tempfile
        from pathlib import Path
        from django.core.management import CommandError
        with tempfile.TemporaryDirectory() as root:
            self.assertIn('my-kit', self.call('new', 'my-kit', '--name', 'My kit', '--dest', root))
            folder = Path(root) / 'my-kit'
            manifest = json.loads((folder / bundle.MANIFEST).read_text())
            self.assertEqual((manifest['id'], manifest['name']), ('my-kit', 'My kit'))
            with self.assertRaises(CommandError):
                self.call('new', 'my-kit', '--dest', root)
            self.assertIn('reverse_text', self.call('validate', str(folder)))
            self.assertIn('livna', self.call('test-tool', str(folder), 'reverse_text', '{"text": "anvil"}'))
            target = Path(root) / 'kit.zip'
            self.call('pack', str(folder), '-o', str(target))
            self.assertEqual(bundle.load_zip(target.read_bytes())[0]['id'], 'my-kit')
            self.assertIn('is valid', self.call('validate', str(target)))
            (folder / 'tools' / 'reverse_text.py').write_text('print("no run function")\n')
            with self.assertRaisesRegex(CommandError, 'run\\(args\\)'):
                self.call('validate', str(folder))
            with self.assertRaises(CommandError):
                self.call('new', 'Bad_Id', '--dest', root)


class PluginToolChatTests(TestCase):
    """Plugin tools join the tool chat catalog, honor approvals and fail closed when the plugin changes."""

    def setUp(self):
        PluginApiTests.setUp(self)
        manifest, files = example('text-toolkit')
        self.row, _ = registry.install(self.tenant.pk, self.project.pk, manifest, files, source='bundled', principal='admin')

    client_for = PluginApiTests.client_for

    def test_catalog_requires_code_execution_and_freezes_the_digest(self):
        with self.assertRaisesRegex(ValueError, 'code execution'):
            tool_jobs.catalog(self.tenant.pk, self.project.pk, [], False, ['text-toolkit/count_words'])
        ProjectPrivacyPolicy.all_objects.create(tenant_id=self.tenant.pk, project=self.project, code_execution=True)
        with patch.object(tool_jobs.tool_sandbox, 'available', return_value={'image': 'pinned'}):
            value = tool_jobs.catalog(self.tenant.pk, self.project.pk, [], False, ['text-toolkit/count_words'])
            with self.assertRaisesRegex(ValueError, 'not installed and enabled'):
                tool_jobs.catalog(self.tenant.pk, self.project.pk, [], False, ['qa-metrics/x'])
        self.assertEqual([t['function']['name'] for t in value['tools']], ['count_words'])
        self.assertEqual(value['bindings']['count_words'], {'kind': 'plugin', 'plugin': 'text-toolkit', 'version': '1.0.0', 'digest': self.row.digest})
        self.assertEqual(tool_jobs.binding_key(value['bindings']['count_words']), 'plugin:text-toolkit')
        registry.verify_pins(self.tenant.pk, self.project.pk, value['plugins'])
        self.row.enabled = False
        self.row.save()
        with self.assertRaisesRegex(ValueError, 'disabled, removed or changed'):
            registry.verify_pins(self.tenant.pk, self.project.pk, value['plugins'])

    def test_handlers_return_json_and_errors_are_reported(self):
        binding = {'kind': 'plugin', 'plugin': 'text-toolkit', 'version': '1.0.0', 'digest': self.row.digest}
        with patch('modelanvil.runners.tool_sandbox.run', side_effect=sandbox_stand_in):
            okay, content = registry.interpret(registry.run_tool(self.tenant.pk, self.project.pk, binding, 'find_pattern',
                                                                 {'pattern': r'\d+', 'text': 'rank 8, alpha 16'}))
            self.assertTrue(okay)
            self.assertEqual([m['match'] for m in json.loads(content)['matches']], ['8', '16'])
            self.row.files = {**self.row.files, 'tools/count_words.py': 'def run(args):\n    raise RuntimeError("boom")\n'}
            self.row.save()
            with self.assertRaisesRegex(ValueError, 'changed after this run started'):
                registry.run_tool(self.tenant.pk, self.project.pk, binding, 'count_words', {'text': 'x'})
            self.row.digest = registry.content_digest(self.row)
            self.row.save()
            okay, content = registry.interpret(registry.run_tool(self.tenant.pk, self.project.pk, {**binding, 'digest': self.row.digest}, 'count_words', {'text': 'x'}))
        self.assertFalse(okay)
        self.assertIn('boom', content)
        self.assertEqual(registry.interpret({'status': 'completed', 'exit_code': 0, 'container_removed': True, 'stdout': 'not json'})[0], False)

    def test_oversized_arguments_never_reach_the_sandbox(self):
        with self.assertRaisesRegex(ValueError, 'source bound'):
            registry.wrap('def run(args):\n    return 1\n', {'text': 'x' * 9000})


class PluginApprovalTests(TestCase):
    """The PR 144 approval prompt applies to plugin tools unchanged."""
    version = ToolRecoveryTests.version

    def setUp(self):
        ToolRecoveryTests.setUp(self)
        manifest, files = example('text-toolkit')
        self.row, _ = registry.install(self.tenant.pk, self.project.pk, manifest, files, source='bundled', principal='admin')

    def request(self):
        job, record, worker, reservation, frozen = ToolRecoveryTests.request(self)
        tool = bundle.descriptor(self.row.manifest['contributes']['tools'][0])
        binding = {'kind': 'plugin', 'plugin': 'text-toolkit', 'version': '1.0.0', 'digest': self.row.digest}
        frozen = {**frozen, 'approval': 'ask', 'catalog': {'tools': [tool], 'servers': {}, 'bindings': {'count_words': binding}, 'sandbox': {'image': 'pinned'},
                                                           'plugins': {'text-toolkit': {'version': '1.0.0', 'digest': self.row.digest}}}}
        record.configuration['frozen'] = frozen
        record.principal_id = 'owner'
        record.input_digest = tool_jobs.digest(frozen)
        record.save()
        job.payload['input_digest'] = record.input_digest
        job.save()
        return job, record, worker, frozen

    def run_job(self, job, worker, frozen):
        ToolRecoveryTests.run_job(self, job, worker, frozen)

    def answer(self, record, decision):
        real_sleep = tool_jobs.time.sleep

        # Patching tool_jobs.time.sleep patches time.sleep everywhere, including subprocess waits
        # in the sandbox stand-in. Only answer while the run is actually waiting for approval.
        def sleep(seconds):
            record.refresh_from_db()
            waiting = record.configuration.get('awaiting_approval')
            if not waiting:
                return real_sleep(seconds)
            self.assertEqual(waiting['binding']['kind'], 'plugin')
            tool_jobs.decide(record, principal='owner', call_id=waiting['id'], decision=decision)
        return patch.object(tool_jobs.time, 'sleep', side_effect=sleep)

    def test_approved_plugin_call_runs_in_the_sandbox_and_the_trace_validates(self):
        from modelanvil.runners.test_tool_approvals import report
        call = '<tool_call>{"name":"count_words","arguments":{"text":"three short words"}}</tool_call>'
        job, record, worker, frozen = self.request()
        with patch.object(runtime, 'generate', side_effect=[report(call), report('It has 3 words.')]), \
                patch.object(tool_jobs.tool_sandbox, 'run', side_effect=sandbox_stand_in) as run, \
                self.answer(record, 'always'):
            self.run_job(job, worker, frozen)
        record.refresh_from_db()
        kinds = [event['kind'] for event in record.configuration['trace']]
        self.assertEqual(kinds, ['model', 'approval_requested', 'approval', 'tool_started', 'tool_result', 'model', 'answer'])
        run.assert_called_once()
        result = next(e for e in record.configuration['trace'] if e['kind'] == 'tool_result')
        self.assertTrue(result['successful'])
        self.assertEqual(json.loads(next(m for m in record.configuration['messages'] if m['role'] == 'tool')['content'])['words'], 3)
        from modelanvil.runners.models import ToolApprovalRule
        self.assertEqual(ToolApprovalRule.all_objects.get().binding, 'plugin:text-toolkit')
        with patch.object(runtime, 'validate_report'):
            self.assertEqual(tool_jobs.validate_trace(record)['tool_calls'], 1)

    def test_denied_plugin_call_never_runs(self):
        from modelanvil.runners.test_tool_approvals import report
        call = '<tool_call>{"name":"count_words","arguments":{"text":"x"}}</tool_call>'
        job, record, worker, frozen = self.request()
        with patch.object(runtime, 'generate', side_effect=[report(call), report('I could not count.')]), \
                patch.object(tool_jobs.tool_sandbox, 'run') as run, self.answer(record, 'deny'):
            self.run_job(job, worker, frozen)
        run.assert_not_called()
        record.refresh_from_db()
        self.assertIn('tool_denied', [event['kind'] for event in record.configuration['trace']])
