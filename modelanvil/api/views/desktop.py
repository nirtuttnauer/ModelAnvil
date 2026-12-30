"""Desktop-app-only endpoints. They answer 404 on server installs."""
from django.conf import settings
from django.http import Http404, HttpResponseRedirect
from django.middleware.csrf import rotate_token
from rest_framework import permissions, serializers
from rest_framework.exceptions import PermissionDenied
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role, role_at_least


class DesktopWorkers(APIView):
    """Health of the recipe and specialist workers managed by the desktop shell."""

    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.VIEWER

    def initial(self, request, *args, **kwargs):
        if not settings.MODELANVIL_DESKTOP:
            raise Http404()
        super().initial(request, *args, **kwargs)

    def get(self, request):
        from modelanvil.desktop import desktop_worker_status
        return Response({'workers': desktop_worker_status()})


class DesktopTrainingRuntime(APIView):
    """Status of the optional training runtime, and a request to install it."""

    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.VIEWER

    def initial(self, request, *args, **kwargs):
        if not settings.MODELANVIL_DESKTOP:
            raise Http404()
        if request.method == 'POST':
            # Installing software on the computer is the owner's decision.
            self.required_role = Role.OWNER
        super().initial(request, *args, **kwargs)

    def get(self, request):
        from modelanvil import desktop_runtime
        return Response(desktop_runtime.status())

    def post(self, request):
        from modelanvil import desktop_runtime
        try:
            return Response(desktop_runtime.start_install(), status=202)
        except ValueError as error:
            raise serializers.ValidationError(str(error)) from None


class DesktopBackup(APIView):
    """Back up this computer's workspace, check a backup, or restore one.

    Owners and administrators can back up and check. Replacing the workspace, and deleting a replaced one, is the owner's.
    A key that is limited to one project can do none of it, because a backup holds every project.
    """

    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ADMIN
    # What each action accepts. Anything else is refused, above all a folder: those come only from the computer's own window.
    ACTIONS = {
        'choose_folder': {'purpose'}, 'backup': {'password'}, 'weekly': {'on'}, 'check': {'backup_id', 'password'},
        'restore': {'backup_id', 'password', 'replace'}, 'cancel': set(), 'restart': set(), 'cancel_restore': set(),
        'remove_previous': {'name'}, 'dismiss': {'what'},
    }
    OWNER_ONLY = {'restore', 'restart', 'cancel_restore', 'remove_previous'}
    AUDITED = {'backup', 'weekly', 'check', 'restore', 'cancel', 'restart', 'cancel_restore', 'remove_previous'}

    def initial(self, request, *args, **kwargs):
        if not settings.MODELANVIL_DESKTOP:
            raise Http404()
        super().initial(request, *args, **kwargs)
        if getattr(request.auth, 'project_id', None):
            raise PermissionDenied('This key is limited to one project, and a backup holds the whole workspace.')

    def get(self, request):
        return Response(self.status(request))

    def status(self, request):
        from modelanvil import desktop_backups
        return {'workspace': self.workspace(request), 'can_restore': self.may_restore(request), **desktop_backups.status()}

    @staticmethod
    def may_restore(request):
        return role_at_least(request.modelanvil_role, Role.OWNER)

    @staticmethod
    def workspace(request):
        return request.auth.tenant.name

    def post(self, request):
        from modelanvil import desktop_backups
        from modelanvil.ops.workspace_backup import BackupError
        data = request.data if isinstance(request.data, dict) else {}
        action = data.get('action')
        if action not in self.ACTIONS:
            raise serializers.ValidationError(f'Use one of: {", ".join(self.ACTIONS)}.')
        if action in self.OWNER_ONLY and not self.may_restore(request):
            raise PermissionDenied('Only an owner of this workspace can replace it or delete an earlier one.')
        extra = set(data) - {'action'} - self.ACTIONS[action]
        if extra:
            raise serializers.ValidationError('Folders are chosen in the window that ModelAnvil opens on this computer, not sent here.'
                                              if extra & {'folder', 'path'} else f'Not used by {action}: {", ".join(sorted(extra))}.')
        for name in ('password', 'backup_id', 'name', 'replace', 'what', 'purpose'):
            if data.get(name) is not None and (not isinstance(data[name], str) or len(data[name]) > 1024):
                raise serializers.ValidationError(f'{name} must be text.')
        try:
            self.run(request, action, data, desktop_backups)
        except desktop_backups.Busy as error:
            return Response({'detail': str(error)}, status=409)
        except BackupError as error:
            raise serializers.ValidationError(str(error)) from None
        if action in self.AUDITED:
            self.record(request, action, data)
        return Response(self.status(request), status=202)

    def run(self, request, action, data, backups):
        from modelanvil import desktop_restore
        password = data.get('password') or None
        if action == 'choose_folder':
            if data.get('purpose') not in ('backup', 'restore'):
                raise serializers.ValidationError('purpose is backup or restore.')
            backups.choose_folder(data['purpose'])
        elif action == 'backup':
            if password:
                from modelanvil.ops.workspace_backup.crypto import check_new_password
                check_new_password(password)
            backups.start_backup(password)
        elif action == 'weekly':
            if not isinstance(data.get('on'), bool):
                raise serializers.ValidationError('on is true or false.')
            backups.set_weekly(data['on'])
        elif action in ('check', 'restore'):
            if action == 'restore' and data.get('replace') != self.workspace(request):
                raise serializers.ValidationError('Confirm the restore by naming the workspace that will be replaced.')
            (backups.start_check if action == 'check' else backups.start_restore)(data.get('backup_id') or '', password)
        elif action == 'cancel':
            backups.cancel()
        elif action == 'restart':
            backups.restart()
        elif action == 'cancel_restore':
            desktop_restore.cancel(backups.home())
        elif action == 'remove_previous':
            if not desktop_restore.remove_previous(backups.home(), data.get('name') or ''):
                raise serializers.ValidationError('That earlier workspace is not here any more.')
        else:
            if data.get('what') not in ('reminder', 'outcome', 'operation'):
                raise serializers.ValidationError('what is reminder, outcome or operation.')
            backups.dismiss(data['what'])

    @staticmethod
    def record(request, action, data):
        """What was done. A password is never part of the record, only whether there was one."""
        from modelanvil.core.models import AuditEvent, record_audit
        details = {key: data[key] for key in ('backup_id', 'on', 'name') if key in data}
        person = request.auth.created_by
        record_audit(AuditEvent.Action.UPDATE, 'workspace_backup', actor_id=person.pk if person else request.modelanvil_actor_id,
                     actor_kind='user' if person else request.modelanvil_actor_kind,
                     input_snapshot={'operation': action, **details,
                                     **({'password_protected': bool(data.get('password'))} if action == 'backup' else {})})


class ModelFiles(APIView):
    """Which folder holds this computer's large files, and moving them to another one, for example on an external drive.

    The desktop app moves them here. A local checkout has no folder window, so it shows the command that does the same.
    Servers have neither, and only say so."""

    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ADMIN
    ACTIONS = ('move', 'move_back', 'cancel', 'restart', 'cancel_move', 'dismiss')

    def initial(self, request, *args, **kwargs):
        super().initial(request, *args, **kwargs)
        if getattr(request.auth, 'project_id', None):
            raise PermissionDenied('This key is limited to one project, and these files belong to the whole workspace.')

    def status(self, request):
        from modelanvil import desktop_files
        if not desktop_files.available():
            return {'available': False}
        return {'available': True, 'can_move': settings.MODELANVIL_DESKTOP and role_at_least(request.modelanvil_role, Role.OWNER), **desktop_files.status()}

    def get(self, request):
        return Response(self.status(request))

    def post(self, request):
        from modelanvil import desktop_backups, desktop_files
        from modelanvil.core.models import AuditEvent, record_audit
        from modelanvil.ops.workspace_backup import BackupError
        if not desktop_files.available():
            raise Http404()
        data = request.data if isinstance(request.data, dict) else {}
        action = data.get('action')
        if action not in self.ACTIONS:
            raise serializers.ValidationError(f'Use one of: {", ".join(self.ACTIONS)}.')
        if set(data) != {'action'}:
            raise serializers.ValidationError('Only action is used. The folder is chosen in the window that ModelAnvil opens on this computer.')
        if not role_at_least(request.modelanvil_role, Role.OWNER):
            raise PermissionDenied('Only an owner of this workspace can move its files.')
        if not settings.MODELANVIL_DESKTOP and action != 'dismiss':
            raise serializers.ValidationError(f'Run this on the computer with ModelAnvil: {desktop_files.COMMAND}')
        try:
            getattr(desktop_files, action)()
        except desktop_backups.Busy as error:
            return Response({'detail': str(error)}, status=409)
        except BackupError as error:
            raise serializers.ValidationError(str(error)) from None
        if action != 'dismiss':
            person = request.auth.created_by
            record_audit(AuditEvent.Action.UPDATE, 'model_files', actor_id=person.pk if person else request.modelanvil_actor_id,
                         actor_kind='user' if person else request.modelanvil_actor_kind, input_snapshot={'operation': action})
        return Response(self.status(request), status=202)


class DesktopKey(APIView):
    """Change the key that protects this computer's saved connections. Keys and saved values are never part of an answer."""

    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.OWNER

    def initial(self, request, *args, **kwargs):
        if not settings.MODELANVIL_DESKTOP:
            raise Http404()
        super().initial(request, *args, **kwargs)
        if getattr(request.auth, 'project_id', None):
            raise PermissionDenied('This key is limited to one project, and saved connections belong to the whole workspace.')

    def get(self, request):
        from modelanvil.core import change_key
        return Response({'can_change': change_key.own_keys(), 'under_way': change_key.under_way(), 'restart_needed': change_key.restart_needed(),
                         'connections': change_key.change(dry_run=True).connections})

    def post(self, request):
        from modelanvil import desktop_backups
        from modelanvil.core import change_key
        from modelanvil.core.models import AuditEvent, record_audit
        data = request.data if isinstance(request.data, dict) else {}
        action, identity = data.get('action'), data.get('new_passport_identity', False)
        if action == 'restart':
            desktop_backups.start_again()
            return Response({'restarting': True}, status=202)
        if action != 'change' or not isinstance(identity, bool):
            raise serializers.ValidationError('action is change or restart, and new_passport_identity is true or false.')
        if not change_key.own_keys():
            raise serializers.ValidationError('The key of this installation comes from its settings. Change it there.')
        try:
            report = change_key.change(identity=identity)
        except change_key.ChangeRunning as error:
            return Response({'detail': str(error)}, status=409)
        except ValueError as error:
            raise serializers.ValidationError(str(error)) from None
        record_audit(AuditEvent.Action.UPDATE, 'installation_key', input_snapshot={
            'finished': report.finished, 'moved': report.count(change_key.MOVED), 'failed': report.count(change_key.FAILED), 'new_passport_identity': identity})
        return Response(report.as_json())


class DesktopSignIn(APIView):
    """The first page the app's window opens: it signs the window in and goes on to the app.

    The address works once and only in this process. The key itself is never in the address or the page."""

    authentication_classes = []
    permission_classes = [permissions.AllowAny]

    def get(self, request):
        from modelanvil.identity import browser_keys
        if not settings.MODELANVIL_DESKTOP:
            raise Http404()
        response = HttpResponseRedirect('/')
        response['Cache-Control'] = 'no-store'
        secret = browser_keys.use_ticket(request.query_params.get('ticket', ''))
        if secret and (key := browser_keys.usable(secret)):
            rotate_token(request)
            browser_keys.save(request, response, browser_keys.with_key(request, secret, key.tenant_id))
        return response
