"""Deleting a dataset or a project for good: first the list, then the deletion (``modelanvil.ops.deletion``)."""
from __future__ import annotations

from django.db import transaction
from django.utils import timezone
from rest_framework import permissions, serializers
from rest_framework.exceptions import NotFound, PermissionDenied
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.artifacts import removal as data
from modelanvil.artifacts.models import Dataset
from modelanvil.core.models import Deletion, record_audit
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity import removal as projects
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Project, Role, key_project_restriction
from modelanvil.ops import deletion


def progress(found):
    return {'state': found.state, 'files_left': len(found.files), 'error': bool(found.error), 'summary': found.summary}


class _DeletionView(APIView):
    """GET lists what goes and what is in the way, or says how far a deletion is. POST with that list's ``digest`` deletes
    it for good, so nothing goes that the person was not shown."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.VIEWER
    delete_role = Role.ENGINEER
    kind = ''
    fields: dict[str, type] = {}

    def get_permissions(self):
        self.required_role = self.delete_role if self.request.method == 'POST' else type(self).required_role
        return super().get_permissions()

    def begun(self, target):
        return Deletion.objects.filter(kind=self.kind, target=target).first()

    def get(self, request, target):
        if found := self.begun(target):
            deletion.run(found.pk)  # a watched deletion moves on without waiting for the clean-up service
            found.refresh_from_db()
            if found.state != Deletion.State.REFUSED:
                return Response(progress(found))
        return Response({'state': None, **self.preview(self.find(target))})

    def post(self, request, target):
        given = request.data if isinstance(request.data, dict) else {}
        wanted = {'digest': str, **self.fields}
        if set(given) - set(wanted) or any(not isinstance(given.get(name, kind()), kind) for name, kind in wanted.items()):
            raise serializers.ValidationError(f'Send only {", ".join(wanted)}, as the list describes them.')
        found = self.begun(target)
        if found is None or found.state == Deletion.State.REFUSED:
            with transaction.atomic():
                item = self.find(target, lock=True)
                shown = self.preview(item)
                self.check(item, shown, given)
                if shown['digest'] != given.get('digest'):
                    return Response({'state': None, 'changed': True, **shown}, status=409)
                found = self.start(item, shown, given)
        else:
            Deletion.all_objects.filter(pk=found.pk).update(next_at=timezone.now())  # asked again: try now
        deletion.run(found.pk)
        found.refresh_from_db()
        return Response(progress(found), status=202)


class DatasetDeletion(_DeletionView):
    """``models_stay`` is the person's answer when models learned from the data: they keep working, without the way back to it."""
    kind = data.DATASET
    fields = {'models_stay': bool}

    def begun(self, target):
        return Deletion.objects.filter(kind=self.kind, target=target, project_id=get_active_project()).first()

    def find(self, target, *, lock=False):
        query = Dataset.objects.filter(dataset_id=target, project_id=get_active_project())
        if (found := (query.select_for_update() if lock else query).first()) is None:
            raise NotFound()
        return found

    def preview(self, item):
        return data.preview(item)

    def check(self, item, shown, given):
        if shown['needed']:
            raise serializers.ValidationError('Something else still needs this data. The list says what.')
        if shown['learned'] and not given.get('models_stay'):
            raise serializers.ValidationError('Models learned from this data. Say that they may stay without it, or keep the data.')

    def start(self, item, shown, given):
        record_audit('dataset.delete', 'dataset', item.dataset_id, input_snapshot={'versions': shown['versions'], 'rows': shown['rows'], 'models_stay': len(shown['learned'])})
        return deletion.start(self.kind, item.dataset_id, item.project, {'models_stay': given.get('models_stay', False)}, tenant=item.tenant_id)


class ProjectDeletion(_DeletionView):
    """Owners only. ``name`` is the project's name, typed by the person."""
    kind = projects.KIND
    required_role = delete_role = Role.OWNER
    fields = {'name': str}

    def initial(self, request, *args, **kwargs):
        super().initial(request, *args, **kwargs)
        only = key_project_restriction(request)
        if only is not None and str(only) != str(kwargs['target']):
            raise PermissionDenied('This key can only manage its own project.')

    def find(self, target, *, lock=False):
        query = Project.objects.filter(tenant_id=get_active_tenant(), pk=target)
        if (found := (query.select_for_update() if lock else query).first()) is None:
            raise NotFound()
        return found

    def preview(self, item):
        return projects.preview(item)

    def check(self, item, shown, given):
        if shown['only_one']:
            raise serializers.ValidationError('This is the only project. Create another one first.')
        if shown['needed']:
            raise serializers.ValidationError('Another project still uses something in this one. The list says what.')
        if given.get('name', '').strip() != item.name.strip():
            raise serializers.ValidationError({'name': 'Type the name of the project to delete it.'})

    def start(self, item, shown, given):
        found = deletion.start(self.kind, item.pk, item, {})
        projects.halt(item)  # its keys stop working now, not when the background gets to it
        record_audit('project.delete', 'deleted_project', item.pk, input_snapshot={item['kind']: item['count'] for item in shown['kinds']})
        return found
