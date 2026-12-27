"""Install, review and toggle project plugins; serve their contributions to the pages."""
from django.db import transaction
from django.http import HttpResponse
from rest_framework import serializers, viewsets
from rest_framework.decorators import action
from rest_framework.exceptions import NotFound
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response

from modelanvil.api.views.activation import selected_project
from modelanvil.core.models import record_audit
from modelanvil.core.privacy import project_policy
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role, role_at_least
from modelanvil.plugins import manifest as bundle
from modelanvil.plugins import registry

PANEL_CSP = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; font-src data:; form-action 'none'; base-uri 'none'"
PLUGIN = r'(?P<plugin_id>[a-z][a-z0-9-]{1,47})'
ITEM = r'[a-z][a-z0-9_-]{0,31}'


class PluginViewSet(viewsets.ViewSet):
    permission_classes = (IsAuthenticated, TenantRBAC)
    parser_classes = (JSONParser, MultiPartParser, FormParser)
    required_role = Role.VIEWER

    def initial(self, request, *args, **kwargs):
        self.required_role = Role.VIEWER if request.method in ('GET', 'HEAD', 'OPTIONS') else Role.ADMIN
        return super().initial(request, *args, **kwargs)

    def _row(self, project, plugin_id):
        row = registry.rows(project.tenant_id, project.pk).filter(plugin_id=plugin_id).first()
        if row is None:
            raise NotFound('This plugin is not installed in this project.')
        return row

    def list(self, request):
        """Installed plugins, the bundled catalog and whether this caller can manage them."""
        project = selected_project()
        installed = [registry.public(row) for row in registry.rows(project.tenant_id, project.pk)]
        versions = {item['id']: item['version'] for item in installed}
        catalog = []
        for plugin_id, (manifest, files) in bundle.bundled().items():
            catalog.append({'id': plugin_id, 'name': manifest['name'], 'version': manifest['version'], 'description': manifest['description'],
                            'author': manifest.get('author', ''), 'license': manifest.get('license', ''),
                            'installed_version': versions.get(plugin_id), 'digest': bundle.digest(manifest, files),
                            'review': bundle.review(manifest)})
        return Response({'installed': installed, 'catalog': catalog, 'limits': bundle.LIMITS,
                         'code_execution': project_policy(project.tenant_id, project.pk)['code_execution'],
                         'can_manage': role_at_least(getattr(request, 'modelanvil_role', None), Role.ADMIN)})

    @action(detail=False, methods=['post'])
    def install(self, request):
        """Install or upgrade a bundled plugin or an uploaded .zip after validating it."""
        project = selected_project()
        upload = request.data.get('file')
        name = request.data.get('bundled')
        try:
            if upload is not None and name is None:
                if not hasattr(upload, 'read') or not 0 < upload.size <= bundle.LIMITS['zip_bytes']:
                    raise bundle.PluginError(f'Upload a .zip of at most {bundle.LIMITS["zip_bytes"] // 1024} KB.')
                manifest, files = bundle.load_zip(upload.read())
                source = 'upload'
            elif isinstance(name, str) and upload is None:
                found = bundle.bundled().get(name)
                if found is None:
                    raise bundle.PluginError('Choose one of the bundled plugins.')
                manifest, files = found
                source = 'bundled'
            else:
                raise bundle.PluginError('Send either "bundled" with a plugin id or a .zip "file".')
            with transaction.atomic():
                row, created = registry.install(project.tenant_id, project.pk, manifest, files, source=source, principal=request.user.pk)
                record_audit('install' if created else 'upgrade', 'plugin', project.pk,
                             input_snapshot={'plugin': row.plugin_id, 'version': row.version, 'digest': row.digest, 'source': source})
        except bundle.PluginError as exc:
            raise serializers.ValidationError({'plugin': str(exc)}) from None
        return Response(registry.public(row), status=201 if created else 200)

    @action(detail=False, methods=['post'], url_path='install-all')
    def install_all(self, request):
        """Install or upgrade every bundled plugin in this project in one step."""
        project = selected_project()
        results = []
        with transaction.atomic():
            for _plugin_id, (manifest, files) in bundle.bundled().items():
                row, created = registry.install(project.tenant_id, project.pk, manifest, files, source='bundled', principal=request.user.pk)
                record_audit('install' if created else 'upgrade', 'plugin', project.pk,
                             input_snapshot={'plugin': row.plugin_id, 'version': row.version, 'digest': row.digest, 'source': 'bundled'})
                results.append(registry.public(row))
        return Response({'installed': results})

    @action(detail=False, methods=['get'])
    def starter(self, request):
        """The starter plugin as a .zip: one example of every contribution type, ready to edit."""
        manifest, files = bundle.load_directory(bundle.BUNDLED_ROOT / '_template')
        response = HttpResponse(bundle.pack(manifest, files), content_type='application/zip')
        response['Content-Disposition'] = 'attachment; filename="modelanvil-plugin-starter.zip"'
        response['Cache-Control'] = 'no-store'
        return response

    def _toggle(self, request, plugin_id, enabled):
        project = selected_project()
        with transaction.atomic():
            row = self._row(project, plugin_id)
            row.enabled = enabled
            row.save(update_fields=['enabled', 'updated_at'])
            record_audit('enable' if enabled else 'disable', 'plugin', project.pk, input_snapshot={'plugin': row.plugin_id, 'version': row.version})
        return Response(registry.public(row))

    @action(detail=False, methods=['post'], url_path=f'{PLUGIN}/enable')
    def enable(self, request, plugin_id=None):
        """Turn a plugin's contributions on in this project."""
        return self._toggle(request, plugin_id, True)

    @action(detail=False, methods=['post'], url_path=f'{PLUGIN}/disable')
    def disable(self, request, plugin_id=None):
        """Turn a plugin's contributions off without removing it."""
        return self._toggle(request, plugin_id, False)

    @action(detail=False, methods=['post'], url_path=f'{PLUGIN}/uninstall')
    def uninstall(self, request, plugin_id=None):
        """Remove a plugin. Evaluation suites keep their frozen metric copies."""
        project = selected_project()
        with transaction.atomic():
            row = self._row(project, plugin_id)
            record_audit('uninstall', 'plugin', project.pk, input_snapshot={'plugin': row.plugin_id, 'version': row.version})
            row.delete()
        return Response(status=204)

    @action(detail=False, methods=['get'])
    def contributions(self, request):
        """Tools, recipes, metrics, training presets and panels from enabled plugins."""
        project = selected_project()
        return Response(registry.contributions(project.tenant_id, project.pk))

    @action(detail=False, methods=['get'], url_path=f'{PLUGIN}/panels/(?P<panel_id>{ITEM})')
    def panel(self, request, plugin_id=None, panel_id=None):
        """Panel HTML and the content policy for its sandboxed frame."""
        project = selected_project()
        row = self._row(project, plugin_id)
        if not row.enabled:
            raise NotFound('Enable this plugin to show its panels.')
        try:
            panel, html = registry.panel_html(row, panel_id)
        except ValueError:
            raise NotFound('This plugin has no such panel.') from None
        response = Response({'plugin': row.plugin_id, 'version': row.version, 'id': panel['id'], 'title': panel['title'],
                             'height': panel.get('height', 320), 'csp': PANEL_CSP, 'html': html})
        response['Cache-Control'] = 'no-store'
        return response

    @action(detail=False, methods=['post'], url_path=f'{PLUGIN}/tools/(?P<tool_name>[A-Za-z][A-Za-z0-9_]{{0,47}})/test')
    def test_tool(self, request, plugin_id=None, tool_name=None):
        """Run one tool in the offline sandbox with sample arguments, outside any chat."""
        from modelanvil.runners import tool_schema
        project = selected_project()
        row = self._row(project, plugin_id)
        if set(request.data) != {'arguments'}:
            raise serializers.ValidationError('Submit {"arguments": {...}}.')
        try:
            item = registry.tool(row, tool_name)
            tool_schema.arguments(tool_name, request.data['arguments'], [bundle.descriptor(item)])
            if not project_policy(project.tenant_id, project.pk)['code_execution']:
                raise ValueError('An administrator must enable code execution in project Privacy first.')
            binding = {'kind': registry.TOOL_KIND, 'plugin': row.plugin_id, 'version': row.version, 'digest': row.digest}
            result = registry.run_tool(project.tenant_id, project.pk, binding, tool_name, request.data['arguments'])
        except (ValueError, OSError) as exc:
            raise serializers.ValidationError({'tool': str(exc)}) from None
        okay, content = registry.interpret(result)
        record_audit('test_tool', 'plugin', project.pk, input_snapshot={'plugin': row.plugin_id, 'tool': tool_name, 'successful': okay})
        return Response({'successful': okay, 'content': content, 'status': result.get('status'),
                         'wall_seconds': result.get('wall_seconds'), 'isolation': result.get('isolation')})
