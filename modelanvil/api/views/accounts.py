"""Self-service local accounts using CSRF-protected HttpOnly browser credentials."""
from datetime import timedelta
import secrets
import uuid

from django.conf import settings
from django.contrib.auth import authenticate
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError as PasswordError
from django.core.mail import send_mail
from django.db import IntegrityError, transaction
from django.db.models import Q
from django.middleware.csrf import rotate_token
from django.utils import timezone
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_protect, ensure_csrf_cookie
from rest_framework import permissions, serializers
from rest_framework.authentication import get_authorization_header
from rest_framework.exceptions import PermissionDenied
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

from modelanvil.builds.models import ModelBuild
from modelanvil.core.models import AuditEvent, record_audit
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity import browser_keys
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import (
    AccountAction, ApiKey, Membership, Project, Role, Team, Tenant, User, generate_api_key, hash_api_key, role_at_least,
)

COOKIE = 'modelanvil_session'
SESSION_NAME = 'Browser session'

#: Roles an invitation can grant, lowest first. Owner access is never handed out by invitation.
INVITABLE_ROLES = (Role.VIEWER, Role.REVIEWER, Role.ENGINEER, Role.MANAGER, Role.ADMIN)
ROLE_SUMMARIES = {
    Role.VIEWER: 'Can look at every project, dataset, run and model, but cannot change anything.',
    Role.REVIEWER: 'Can look at everything and record accept or reject decisions, and check and approve blind tests.',
    Role.ENGINEER: 'Can import data and models, train, evaluate and deploy.',
    Role.MANAGER: 'Engineer access plus budgets, releases, sharing between projects and project setup.',
    Role.ADMIN: 'Manager access plus teammates, workers, compute and settings.',
}


#: What only the Advanced pages of the app change. Builds, models, data, chat and the inbox leave other records.
ADVANCED_RECORDS = (
    'alignment_run', 'improvement_decision', 'release_version', 'serving_endpoint',
    'labeling_campaign', 'labeling_batch', 'labeling_cycle', 'annotation_task', 'annotation_review', 'annotation_snapshot',
    'context_recipe', 'context_recipe_version', 'context_experiment', 'knowledge_index', 'knowledge_folder', 'rag_source',
    'worker_pool', 'budget_policy', 'plugin', 'compute_allocation',
)


def used_advanced_tools(keys):
    """Whether these API keys or browser sessions changed something with an Advanced tool, going by the audit log."""
    events = AuditEvent.all_objects.filter(actor_id__in=keys)
    # The older first-run guide made the sample labels, and a build trains by itself: neither says anything about the person.
    if events.filter(resource_type__in=ADVANCED_RECORDS).filter(~Q(input_snapshot__has_key='onboarding_sample')).exists():
        return True
    trained = {str(run) for run in events.filter(resource_type='training_run', resource_id__isnull=False).values_list('resource_id', flat=True)}
    return bool(trained - set(ModelBuild.all_objects.filter(training_run__in=trained).values_list('training_run', flat=True)))


def can_invite(role):
    return role_at_least(role, Role.ADMIN)


def member_limit():
    return max(0, int(getattr(settings, 'MODELANVIL_WORKSPACE_MEMBER_LIMIT', 50) or 0))


class AccountInput(serializers.Serializer):
    email = serializers.EmailField(max_length=254)
    password = serializers.CharField(trim_whitespace=False, min_length=1, max_length=256, write_only=True)
    name = serializers.CharField(max_length=100, required=False)


def browser_session(request, user, membership):
    secret, hashed = generate_api_key()
    ApiKey.objects.create(tenant=membership.tenant, role=membership.role, created_by=user,
                          name=SESSION_NAME, secret_hash=hashed, expires_at=timezone.now() + timedelta(hours=24))
    rotate_token(request)
    response = Response({'token': 'session', 'name': user.name, 'organization': str(membership.tenant_id), 'role': membership.role})
    response.set_cookie(COOKIE, secret, max_age=86400, httponly=True, secure=not settings.DEBUG,
                        samesite='Lax', path='/api/v1/')
    if browser_keys.entries(request):
        browser_keys.save(request, response, [])
    response['Cache-Control'] = 'no-store'
    return response


def key_token(key):
    """What the web app remembers about a connected key. It names the workspace and opens nothing."""
    return f'key:{key.tenant_id}'


class BrowserKey(APIView):
    """Connect this browser with an API key. It arrives once, in the ``Authorization`` header, and stays in a cookie that page
    scripts cannot read."""

    permission_classes = [permissions.IsAuthenticated]

    def post(self, request):
        header = get_authorization_header(request).decode('latin-1').split()
        if len(header) != 2 or not header[1].startswith('mkv_') or not isinstance(request.auth, ApiKey):
            raise serializers.ValidationError('Send the API key to connect in the Authorization header.')
        rotate_token(request)
        response = Response({'token': key_token(request.auth)})
        browser_keys.save(request, response, browser_keys.with_key(request, header[1], request.auth.tenant_id))
        response['Cache-Control'] = 'no-store'
        return response


@method_decorator(ensure_csrf_cookie, name='dispatch')
class AccountStatus(APIView):
    authentication_classes = []
    permission_classes = [permissions.AllowAny]

    def get(self, request):
        secret = request.COOKIES.get(COOKIE, '')
        key = ApiKey.objects.filter(secret_hash=hash_api_key(secret), is_active=True, expires_at__gt=timezone.now(),
            tenant__status='active', created_by__is_active=True).first() if secret else None
        membership = Membership.objects.filter(tenant_id=key.tenant_id, user_id=key.created_by_id).first() if key else None
        authenticated = bool(membership)
        response = Response({'signup_enabled': settings.MODELANVIL_SELF_SERVICE_ACCOUNTS, 'authenticated': authenticated,
            'role': membership.role if membership else None, 'can_invite': bool(membership and can_invite(membership.role)),
            'email': key.created_by.email if membership else None})
        # What a page that remembers nothing should use. Keys that no longer work leave the browser here.
        found = browser_keys.entries(request)
        working = {entry: connected for entry in found if (connected := browser_keys.usable(entry))}
        response.data['token'] = next((key_token(connected) for connected in working.values()), 'session' if authenticated else None)
        # Every workspace this browser can open, so the page can offer them all after a reload. Never a key.
        opens = [(key_token(connected), connected.tenant) for connected in working.values()] + ([('session', key.tenant)] if authenticated else [])
        response.data['workspaces'] = [{'token': token, 'tenant_id': str(tenant.pk), 'name': tenant.name} for token, tenant in opens]
        if len(working) < len(found):
            browser_keys.save(request, response, list(working))
        response['Cache-Control'] = 'no-store'
        return response


@method_decorator(csrf_protect, name='dispatch')
class AccountSignUp(APIView):
    authentication_classes = []
    permission_classes = [permissions.AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = 'accounts'

    def post(self, request):
        if not settings.MODELANVIL_SELF_SERVICE_ACCOUNTS:
            return Response({'detail': 'Account creation is disabled on this installation. Sign in or request access from its owner.'}, status=403)
        serializer = AccountInput(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        if len(data['password']) < 10:
            raise serializers.ValidationError({'password': 'Use at least 10 characters.'})
        user = User(email=data['email'].lower(), name=data.get('name') or 'My workspace', advanced_tools=False)
        try:
            validate_password(data['password'], user)
        except PasswordError as exc:
            raise serializers.ValidationError({'password': exc.messages}) from None
        try:
            with transaction.atomic():
                user.set_password(data['password'])
                user.save()
                tenant = Tenant.objects.create(slug=f'workspace-{uuid.uuid4().hex}', name=f'{user.name} workspace')
                membership = Membership.objects.create(tenant=tenant, user=user, role=Role.OWNER)
                team = Team.objects.create(tenant_id=tenant.pk, name='My team', slug='my-team')
                Project.objects.create(tenant_id=tenant.pk, team=team, name='My first model', slug='first-fine-tune')
                return browser_session(request, user, membership)
        except IntegrityError:
            raise serializers.ValidationError('An account already uses this email. Sign in instead.') from None


@method_decorator(csrf_protect, name='dispatch')
class AccountSignIn(AccountSignUp):
    def post(self, request):
        serializer = AccountInput(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        user = authenticate(request, username=data['email'].lower(), password=data['password'])
        membership = Membership.objects.filter(user=user, tenant__status='active').order_by('-role_rank').first() if user else None
        if not user or not membership:
            return Response({'detail': 'Email or password is incorrect, or workspace access is unavailable.'}, status=401)
        return browser_session(request, user, membership)


def issue_action(purpose, email, *, tenant=None, project=None, role=Role.ENGINEER, hours=1):
    secret = secrets.token_urlsafe(24)
    prior = AccountAction.objects.filter(purpose=purpose, email=email.lower(), used_at__isnull=True)
    if purpose == AccountAction.Purpose.INVITATION:
        prior = prior.filter(tenant=tenant)
    prior.update(revoked_at=timezone.now())
    AccountAction.objects.create(purpose=purpose, email=email.lower(), secret_hash=hash_api_key(secret),
        tenant=tenant, project=project, role=role, expires_at=timezone.now() + timedelta(hours=hours))
    return secret


def open_action(purpose, email, secret):
    action = AccountAction.objects.filter(purpose=purpose, email=email.lower(), secret_hash=hash_api_key(secret),
        used_at__isnull=True, revoked_at__isnull=True, expires_at__gt=timezone.now()).first()
    if action is None:
        raise serializers.ValidationError('That code is invalid or expired. Request a new one.')
    return action


def consume_action(action):
    now = timezone.now()
    if AccountAction.objects.filter(pk=action.pk, used_at__isnull=True, revoked_at__isnull=True, expires_at__gt=now).update(used_at=now) != 1:
        raise serializers.ValidationError('That code is invalid or expired. Request a new one.')


def apply_password(user, password):
    if len(password) < 10:
        raise serializers.ValidationError({'password': 'Use at least 10 characters.'})
    try:
        validate_password(password, user)
    except PasswordError as exc:
        raise serializers.ValidationError({'password': exc.messages}) from None
    user.set_password(password)
    if user.pk:
        user.save(update_fields=['password'])


@method_decorator(csrf_protect, name='dispatch')
class AccountPasswordReset(APIView):
    authentication_classes = []
    permission_classes = [permissions.AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = 'accounts'

    def post(self, request):
        email = serializers.EmailField().run_validation(request.data.get('email', '')).lower()
        user = User.objects.filter(email=email, is_active=True).first()
        code = issue_action(AccountAction.Purpose.PASSWORD_RESET, email, hours=1) if user else None
        payload = {'status': 'ok'}
        if settings.MODELANVIL_SEND_RESET_EMAIL and settings.EMAIL_HOST:
            if code:
                try:
                    send_mail(
                        'ModelAnvil password reset',
                        f'Your ModelAnvil reset code is {code}. It expires in one hour. If you did not request this, ignore this message.',
                        getattr(settings, 'DEFAULT_FROM_EMAIL', 'root@localhost'),
                        [email],
                        fail_silently=False,
                    )
                except Exception:
                    code = None
            payload['delivery'] = 'If this address has an account, reset instructions were emailed.'
        elif code and settings.DEBUG and getattr(settings, 'MODELANVIL_SHOW_RESET_CODE', False):
            payload['reset_code'] = code
            payload['delivery'] = 'This installation has no email delivery. Use the reset code below.'
        else:
            payload['delivery'] = 'Email delivery is not configured on this installation.'
        return Response(payload)


@method_decorator(csrf_protect, name='dispatch')
class AccountPasswordResetConfirm(APIView):
    authentication_classes = []
    permission_classes = [permissions.AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = 'accounts'

    @transaction.atomic
    def post(self, request):
        email = serializers.EmailField().run_validation(request.data.get('email', '')).lower()
        password = serializers.CharField(trim_whitespace=False, min_length=1, max_length=256).run_validation(request.data.get('password', ''))
        secret = serializers.CharField(trim_whitespace=False, min_length=8, max_length=128).run_validation(request.data.get('code', ''))
        action = open_action(AccountAction.Purpose.PASSWORD_RESET, email, secret)
        user = User.objects.filter(email=email, is_active=True).first()
        membership = Membership.objects.filter(user=user, tenant__status='active').order_by('-role_rank').first() if user else None
        if not user or not membership:
            raise serializers.ValidationError('That code is invalid or expired. Request a new one.')
        consume_action(action)
        apply_password(user, password)
        ApiKey.objects.filter(created_by=user, is_active=True).update(is_active=False)
        return browser_session(request, user, membership)


class AccountInvite(APIView):
    http_method_names = ["get", "post", "head", "options"]
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ADMIN
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = 'accounts'

    def get(self, request):
        tenant = get_active_tenant()
        now = timezone.now()
        invitations = AccountAction.objects.filter(tenant_id=tenant, purpose=AccountAction.Purpose.INVITATION).order_by('-created_at')[:50]
        members = Membership.objects.filter(tenant_id=tenant).select_related('user').order_by('-role_rank', 'created_at')
        caller = getattr(request, 'modelanvil_role', None)
        limit = member_limit()
        pending = self.pending(tenant).count()
        response = Response({
            'invitations': [{'id': str(a.pk), 'email': a.email, 'role': a.role, 'expires_at': a.expires_at,
                'status': 'revoked' if a.revoked_at else 'accepted' if a.used_at else 'expired' if a.expires_at <= now else 'pending'}
                for a in invitations],
            'members': [{'id': str(m.pk), 'email': m.user.email, 'name': m.user.name, 'role': m.role,
                'joined_at': m.created_at, 'can_manage': m.role != Role.OWNER and role_at_least(caller, m.role)} for m in members],
            'roles': [{'id': role, 'summary': ROLE_SUMMARIES[role]} for role in INVITABLE_ROLES if role_at_least(caller, role)],
            'member_limit': limit or None, 'seats_used': len(members) + pending,
        })
        response['Cache-Control'] = 'no-store'
        return response

    @staticmethod
    def pending(tenant_id):
        return AccountAction.objects.filter(purpose=AccountAction.Purpose.INVITATION, tenant_id=tenant_id, used_at__isnull=True,
                                            revoked_at__isnull=True, expires_at__gt=timezone.now())

    @transaction.atomic
    def post(self, request):
        email = serializers.EmailField().run_validation(request.data.get('email', '')).lower()
        role = request.data.get('role') or Role.REVIEWER
        if role not in INVITABLE_ROLES:
            raise serializers.ValidationError({'role': 'Choose viewer, reviewer, engineer, manager or admin.'})
        if not role_at_least(getattr(request, 'modelanvil_role', None), role):
            raise serializers.ValidationError({'role': 'You can only invite someone to a role up to your own.'})
        tenant_id = get_active_tenant()
        # The tenant row lock serializes invitations, so two at once cannot pass the seat check together.
        tenant = Tenant.objects.select_for_update().get(pk=tenant_id)
        project_id = get_active_project()
        project = Project.objects.filter(pk=project_id, tenant_id=tenant_id).first() if project_id else Project.objects.filter(tenant_id=tenant_id).order_by('created_at').first()
        if project is None:
            raise serializers.ValidationError('Create a project before inviting a teammate.')
        if Membership.objects.filter(tenant_id=tenant_id, user__email=email).exists():
            raise serializers.ValidationError('That person is already a member of this workspace.')
        if User.objects.filter(email=email).exists():
            raise serializers.ValidationError('That email already has a workspace account.')
        limit = member_limit()
        pending = self.pending(tenant_id).exclude(email=email).count()
        if limit and Membership.objects.filter(tenant_id=tenant_id).count() + pending >= limit:
            raise serializers.ValidationError(f'This workspace has reached its limit of {limit} members and pending invitations. '
                                              'Revoke an unused invitation or remove a member first.')
        code = issue_action(AccountAction.Purpose.INVITATION, email, tenant=tenant, project=project, role=role, hours=72)
        invitation = self.pending(tenant_id).filter(email=email).latest('created_at')
        record_audit('invitation.create', 'invitation', invitation.pk, input_snapshot={'role': role})
        delivery = 'Share this one-time code privately. It expires in 72 hours.'
        if getattr(settings, 'MODELANVIL_SEND_INVITE_EMAIL', False) and settings.EMAIL_HOST:
            try:
                send_mail('You are invited to a ModelAnvil workspace',
                          f'You were invited to {tenant.name} as {Role(role).label.lower()}. '
                          f'Open ModelAnvil, choose "Join with an invitation" and enter this email with the code {code}. It expires in 72 hours.',
                          getattr(settings, 'DEFAULT_FROM_EMAIL', 'root@localhost'), [email], fail_silently=False)
                delivery = 'The invitation code was emailed. You can also share the code below privately.'
            except Exception:
                delivery = 'The invitation email could not be sent. Share this one-time code privately instead.'
        response = Response({'email': email, 'invite_code': code, 'role': role, 'role_summary': ROLE_SUMMARIES[role],
            'delivery': delivery, 'expires_in_hours': 72}, status=201)
        response['Cache-Control'] = 'no-store'
        return response

    @transaction.atomic
    def delete(self, request, invitation_id):
        Tenant.objects.select_for_update().get(pk=get_active_tenant())
        action = AccountAction.objects.filter(pk=invitation_id, tenant_id=get_active_tenant(), purpose=AccountAction.Purpose.INVITATION).first()
        if action is None:
            return Response(status=404)
        if action.used_at:
            raise serializers.ValidationError('This invitation was accepted. Remove the membership to revoke access.')
        if not action.revoked_at:
            action.revoked_at = timezone.now()
            action.save(update_fields=['revoked_at'])
            record_audit('invitation.delete', 'invitation', action.pk, input_snapshot={'role': action.role})
        return Response(status=204)


class AccountInviteRevoke(AccountInvite):
    http_method_names = ["delete", "options"]


class AccountAccess(APIView):
    permission_classes = [permissions.IsAuthenticated]

    def get(self, request):
        role = getattr(request, 'modelanvil_role', None)
        if role is None:
            # A Django admin session authenticates the user but carries no
            # ModelAnvil tenant role; only API keys and browser sessions do.
            raise PermissionDenied('A ModelAnvil API key or browser session is required.')
        response = Response({'role': role})
        response['Cache-Control'] = 'no-store'
        return response


class AccountPreferences(APIView):
    """How the app looks for this person. It never decides what they may do.

    An API key belongs to a program or to nobody in particular, so the browser keeps the choice for it instead."""
    permission_classes = [permissions.IsAuthenticated]

    @staticmethod
    def person(request):
        return request.auth.created_by if getattr(request, 'modelanvil_cookie_auth', False) else None

    def get(self, request):
        if getattr(request, 'modelanvil_role', None) is None:
            raise PermissionDenied('A ModelAnvil API key or browser session is required.')
        person = self.person(request)
        chosen = person.advanced_tools if person else None
        keys = ApiKey.objects.filter(created_by=person).values('pk') if person else [request.auth.pk]
        response = Response({'saved_in': 'account' if person else 'browser', 'advanced_tools': chosen,
                             'used_advanced_tools': used_advanced_tools(keys) if chosen is None else None})
        response['Cache-Control'] = 'no-store'
        return response

    def patch(self, request):
        person = self.person(request)
        if person is None:
            raise PermissionDenied('Sign in with an account to save this choice. With an API key, the browser keeps it.')
        person.advanced_tools = serializers.BooleanField().run_validation(request.data.get('advanced_tools'))
        person.save(update_fields=['advanced_tools'])
        return self.get(request)


@method_decorator(csrf_protect, name='dispatch')
class AccountInviteAccept(APIView):
    authentication_classes = []
    permission_classes = [permissions.AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = 'accounts'

    def post(self, request):
        email = serializers.EmailField().run_validation(request.data.get('email', '')).lower()
        name = serializers.CharField(max_length=100, required=False).run_validation(request.data.get('name') or 'Teammate')
        password = serializers.CharField(trim_whitespace=False, min_length=1, max_length=256).run_validation(request.data.get('password', ''))
        secret = serializers.CharField(trim_whitespace=False, min_length=8, max_length=128).run_validation(request.data.get('code', ''))
        action = open_action(AccountAction.Purpose.INVITATION, email, secret)
        if not action.tenant_id or not action.tenant.is_active() or action.role not in INVITABLE_ROLES:
            raise serializers.ValidationError('That invitation is no longer available.')
        try:
            with transaction.atomic():
                Tenant.objects.select_for_update().get(pk=action.tenant_id)
                consume_action(action)
                user = User(email=email, name=name or 'Teammate', advanced_tools=False)
                apply_password(user, password)
                user.save()
                membership = Membership.objects.create(tenant=action.tenant, user=user, role=action.role)
                record_audit('invitation.accept', 'invitation', action.pk, actor_id=user.pk, actor_kind='user', tenant_id=action.tenant_id,
                             input_snapshot={'role': action.role, 'membership': str(membership.pk)})
        except IntegrityError:
            raise serializers.ValidationError('That email already has an account.') from None
        return browser_session(request, user, membership)


@method_decorator(csrf_protect, name='dispatch')
class AccountSignOut(APIView):
    """End the account's session and forget the keys connected in this browser. The keys themselves keep working elsewhere.

    Not behind authentication: somebody whose key was removed must still be able to leave."""

    authentication_classes = []
    permission_classes = [permissions.AllowAny]

    def post(self, request):
        if secret := request.COOKIES.get(COOKIE, ''):
            ApiKey.objects.filter(secret_hash=hash_api_key(secret), name=SESSION_NAME).update(is_active=False)
        response = Response(status=204)
        response.delete_cookie(COOKIE, path='/api/v1/', samesite='Lax')
        browser_keys.save(request, response, [])
        return response
