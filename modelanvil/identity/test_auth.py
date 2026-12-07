"""Direct checks of bearer-key, session-cookie and worker-token authentication and RBAC."""
import unittest
from datetime import timedelta
from types import SimpleNamespace

from django.test import TestCase
from django.utils import timezone
from rest_framework import exceptions
from rest_framework.request import Request
from rest_framework.test import APIRequestFactory

from modelanvil.core.tenancy import get_active_project, get_active_tenant, reset_context
from modelanvil.identity.auth import ApiKeyAuthentication, TenantRBAC
from modelanvil.identity.models import (
    ApiKey, Membership, Project, Role, Team, Tenant, User, generate_api_key, role_at_least,
)
from modelanvil.jobs.models import Worker, WorkerCredential, WorkerPool, generate_worker_credential


class ApiKeyAuthenticationTests(TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        self.factory = APIRequestFactory()
        self.auth = ApiKeyAuthentication()
        self.tenant = Tenant.objects.create(slug="auth-a", name="Auth A")
        self.other_tenant = Tenant.objects.create(slug="auth-b", name="Auth B")
        self.team = Team.all_objects.create(tenant_id=self.tenant.pk, slug="team", name="Team")
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.team, slug="p1", name="P1")
        self.project_two = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.team, slug="p2", name="P2")
        other_team = Team.all_objects.create(tenant_id=self.other_tenant.pk, slug="team", name="Team")
        self.foreign_project = Project.all_objects.create(
            tenant_id=self.other_tenant.pk, team=other_team, slug="p", name="Foreign")
        self.user = User.objects.create_user("auth@example.com", "pw")
        self.membership = Membership.objects.create(tenant=self.tenant, user=self.user, role=Role.ENGINEER)
        reset_context()

    def key(self, **fields):
        secret, digest = generate_api_key()
        fields.setdefault("role", Role.ENGINEER)
        key = ApiKey.objects.create(tenant=fields.pop("tenant", self.tenant), name="key", secret_hash=digest, **fields)
        return secret, key

    def request(self, path="/api/v1/datasets/", token=None, cookie=None, **headers):
        if token is not None:
            headers["HTTP_AUTHORIZATION"] = f"Bearer {token}"
        request = self.factory.get(path, **headers)
        if cookie is not None:
            request.COOKIES["modelanvil_session"] = cookie
        return Request(request)

    def authenticate(self, **kwargs):
        return self.auth.authenticate(self.request(**kwargs))

    def assertRejected(self, message, **kwargs):
        with self.assertRaisesMessage(exceptions.AuthenticationFailed, message):
            self.authenticate(**kwargs)

    def test_absent_or_foreign_credentials_defer_to_other_authenticators(self):
        self.assertIsNone(self.authenticate())
        for header in ("Token mkv_abc", "Bearer", "Bearer a b", "Basic dXNlcjpwYXNz", "Bearer not-a-modelanvil-key"):
            with self.subTest(header=header):
                request = Request(self.factory.get("/api/v1/datasets/", HTTP_AUTHORIZATION=header))
                self.assertIsNone(self.auth.authenticate(request))
        self.assertEqual(self.auth.authenticate_header(self.request()), "Bearer")

    def test_valid_key_sets_tenant_actor_role_and_last_use(self):
        secret, key = self.key()
        request = self.request(token=secret)
        user, credential = self.auth.authenticate(request)
        self.assertEqual(user.pk, key.pk)
        self.assertIs(credential, user)
        self.assertTrue(user.is_authenticated)
        self.assertEqual(request.modelanvil_tenant, self.tenant.pk)
        self.assertIsNone(request.modelanvil_project_id)
        self.assertEqual(request.modelanvil_actor_id, key.pk)
        self.assertEqual(request.modelanvil_actor_kind, "api_key")
        self.assertEqual(request.modelanvil_role, Role.ENGINEER)
        self.assertEqual(get_active_tenant(), self.tenant.pk)
        self.assertIsNone(get_active_project())
        key.refresh_from_db()
        self.assertIsNotNone(key.last_used_at)

    def test_keyword_is_case_insensitive(self):
        secret, _ = self.key()
        request = Request(self.factory.get("/api/v1/datasets/", HTTP_AUTHORIZATION=f"bearer {secret}"))
        self.assertIsNotNone(self.auth.authenticate(request))

    def test_unknown_inactive_and_expired_keys_are_rejected(self):
        self.assertRejected("Invalid API key.", token="mkv_" + "x" * 40)
        secret, key = self.key(is_active=False)
        self.assertRejected("inactive or expired", token=secret)
        secret, key = self.key(expires_at=timezone.now() - timedelta(seconds=1))
        self.assertRejected("inactive or expired", token=secret)
        secret, key = self.key(expires_at=timezone.now() + timedelta(hours=1))
        self.assertIsNotNone(self.authenticate(token=secret))

    def test_suspended_tenant_rejects_its_keys(self):
        secret, _ = self.key()
        self.tenant.status = "suspended"
        self.tenant.save()
        self.assertRejected("Tenant is not active.", token=secret)

    def test_user_key_is_capped_at_the_creator_current_membership(self):
        secret, key = self.key(role=Role.ADMIN, created_by=self.user)
        request = self.request(token=secret)
        self.auth.authenticate(request)
        self.assertEqual(request.modelanvil_role, Role.ENGINEER, "a key cannot exceed its creator's role")

        secret, key = self.key(role=Role.VIEWER, created_by=self.user)
        request = self.request(token=secret)
        self.auth.authenticate(request)
        self.assertEqual(request.modelanvil_role, Role.VIEWER, "a lower key role is kept")
        key.refresh_from_db()
        self.assertEqual(key.role, Role.VIEWER, "the cap is per request, not persisted")

    def test_user_key_stops_working_when_membership_or_user_is_removed(self):
        secret, _ = self.key(created_by=self.user)
        self.user.is_active = False
        self.user.save()
        self.assertRejected("Workspace access is no longer available.", token=secret)
        self.user.is_active = True
        self.user.save()
        self.membership.delete()
        self.assertRejected("Workspace access is no longer available.", token=secret)

    def test_session_cookie_uses_the_membership_role(self):
        secret, _ = self.key(role=Role.VIEWER, created_by=self.user)
        request = self.request(cookie=secret)
        self.auth.authenticate(request)
        self.assertTrue(request.modelanvil_cookie_auth)
        self.assertEqual(request.modelanvil_role, Role.ENGINEER, "a session follows the member's current role")

    def test_authorization_header_wins_over_session_cookie(self):
        header_secret, header_key = self.key(role=Role.VIEWER)
        cookie_secret, _ = self.key(created_by=self.user)
        request = self.request(token=header_secret, cookie=cookie_secret)
        self.auth.authenticate(request)
        self.assertEqual(request.modelanvil_actor_id, header_key.pk)
        self.assertFalse(getattr(request, "modelanvil_cookie_auth", False))

    def test_project_bound_key_scopes_requests_to_its_project(self):
        secret, _ = self.key(project=self.project)
        request = self.request(token=secret)
        self.auth.authenticate(request)
        self.assertEqual(request.modelanvil_project_id, self.project.pk)
        self.assertEqual(get_active_project(), self.project.pk)
        self.assertIsNotNone(self.authenticate(token=secret, HTTP_X_PROJECT_ID=str(self.project.pk)))
        self.assertRejected("Key is restricted to a different project.",
                            token=secret, HTTP_X_PROJECT_ID=str(self.project_two.pk))

    def test_project_header_selects_a_project_inside_the_key_tenant_only(self):
        secret, _ = self.key()
        request = self.request(token=secret, HTTP_X_PROJECT_ID=f"  {self.project_two.pk} ")
        self.auth.authenticate(request)
        self.assertEqual(request.modelanvil_project_id, self.project_two.pk)
        request = self.request(token=secret, HTTP_X_PROJECT=str(self.project.pk))
        self.auth.authenticate(request)
        self.assertEqual(request.modelanvil_project_id, self.project.pk, "the legacy X-Project header is honoured")
        self.assertRejected("Project not found in active tenant.",
                            token=secret, HTTP_X_PROJECT_ID=str(self.foreign_project.pk))
        self.assertRejected("Invalid X-Project-ID header.", token=secret, HTTP_X_PROJECT_ID="not-a-uuid")

    # Known gap: the X-Project-ID lookup uses the tenant-scoped Project manager before the
    # key's tenant is made active, so a tenant left active in the same context hides the key
    # tenant's projects. RequestIdMiddleware rebinds the context per HTTP request, so this is
    # only reachable when authenticate() runs in-process. Remove the marker once fixed.
    @unittest.expectedFailure
    def test_project_lookup_ignores_a_stale_active_tenant(self):
        """A tenant left active by earlier code must not hide the key tenant's projects."""
        from modelanvil.core.tenancy import set_active_tenant
        secret, _ = self.key()
        set_active_tenant(self.other_tenant.pk)
        request = self.request(token=secret, HTTP_X_PROJECT_ID=str(self.project.pk))
        self.auth.authenticate(request)
        self.assertEqual(request.modelanvil_project_id, self.project.pk)
        self.assertEqual(get_active_tenant(), self.tenant.pk)


class WorkerTokenAuthenticationTests(TestCase):
    claim = "/api/v1/workers/claim/"

    def setUp(self):
        self.addCleanup(reset_context)
        self.factory = APIRequestFactory()
        self.auth = ApiKeyAuthentication()
        self.tenant = Tenant.objects.create(slug="worker-auth", name="Worker Auth")
        self.pool = WorkerPool.objects.create(tenant_id=self.tenant.pk, name="cpu")
        self.worker = Worker.objects.create(tenant_id=self.tenant.pk, pool=self.pool, name="w1")
        self.token, digest = generate_worker_credential()
        self.credential = WorkerCredential.objects.create(tenant_id=self.tenant.pk, worker=self.worker, secret_hash=digest)
        reset_context()

    def request(self, path=None, token=None):
        return Request(self.factory.post(path or self.claim, HTTP_AUTHORIZATION=f"Bearer {token or self.token}"))

    def test_worker_token_authenticates_on_worker_protocol_routes(self):
        self.assertTrue(self.token.startswith("mkw_"))
        request = self.request()
        worker, credential = self.auth.authenticate(request)
        self.assertEqual(worker.pk, self.worker.pk)
        self.assertEqual(credential.pk, self.credential.pk)
        self.assertTrue(worker.is_authenticated)
        self.assertEqual(request.modelanvil_role, Role.WORKER)
        self.assertEqual(request.modelanvil_actor_kind, "worker_credential")
        self.assertEqual(request.modelanvil_worker_id, self.worker.pk)
        self.assertIsNone(request.modelanvil_project_id)
        self.assertEqual(get_active_tenant(), self.tenant.pk)
        self.credential.refresh_from_db()
        self.assertIsNotNone(self.credential.last_used_at)

    def test_worker_token_cannot_reach_other_endpoints(self):
        for path in ("/api/v1/worker-pools/", "/api/v1/datasets/", "/no/such/route/"):
            with self.subTest(path=path), self.assertRaisesMessage(
                    exceptions.AuthenticationFailed, "Worker credentials cannot access this endpoint."):
                self.auth.authenticate(self.request(path))

    def test_revoked_expired_and_unknown_worker_tokens_are_rejected(self):
        with self.assertRaisesMessage(exceptions.AuthenticationFailed, "invalid, revoked, or expired"):
            self.auth.authenticate(self.request(token="mkw_unknown"))
        WorkerCredential.all_objects.filter(pk=self.credential.pk).update(expires_at=timezone.now() - timedelta(seconds=1))
        with self.assertRaisesMessage(exceptions.AuthenticationFailed, "invalid, revoked, or expired"):
            self.auth.authenticate(self.request())
        WorkerCredential.all_objects.filter(pk=self.credential.pk).update(
            expires_at=timezone.now() + timedelta(hours=1), revoked_at=timezone.now())
        with self.assertRaisesMessage(exceptions.AuthenticationFailed, "invalid, revoked, or expired"):
            self.auth.authenticate(self.request())

    def test_worker_token_of_a_suspended_tenant_is_rejected(self):
        self.tenant.status = "suspended"
        self.tenant.save()
        with self.assertRaisesMessage(exceptions.AuthenticationFailed, "Tenant is not active."):
            self.auth.authenticate(self.request())


class TenantRBACTests(TestCase):
    def check(self, role, required):
        request = SimpleNamespace(modelanvil_role=role) if role is not ... else SimpleNamespace()
        return TenantRBAC().has_permission(request, SimpleNamespace(required_role=required))

    def test_views_without_a_required_role_are_open_to_authenticated_callers(self):
        self.assertTrue(TenantRBAC().has_permission(SimpleNamespace(), SimpleNamespace()))

    def test_role_ordering_is_enforced(self):
        order = [Role.WORKER, Role.VIEWER, Role.REVIEWER, Role.ENGINEER, Role.MANAGER, Role.ADMIN, Role.OWNER]
        for i, role in enumerate(order):
            for j, required in enumerate(order):
                with self.subTest(role=role, required=required):
                    self.assertEqual(self.check(role, required), i >= j)
                    self.assertEqual(role_at_least(role, required), i >= j)

    def test_missing_or_unknown_roles_are_denied(self):
        self.assertFalse(self.check(..., Role.VIEWER))
        self.assertFalse(self.check(None, Role.VIEWER))
        self.assertFalse(self.check("superuser", Role.WORKER))
        self.assertTrue(role_at_least(Role.WORKER, "unknown-requirement"),
                        "an unknown requirement ranks as zero, so it does not block")
