"""API keys that a browser uses: kept in a cookie that page scripts cannot read, instead of in the page's storage.

The cookie lists the keys connected in this browser, separated by dots, the newest first. The page says which workspace a
request is for in the ``X-Workspace`` header, so two tabs can show two workspaces: a workspace id, or ``account`` for the
signed-in account, whose own cookie is ``modelanvil_session``. Every request that uses a cookie to change something must also
carry the CSRF token, which another site cannot read. Apps and agents keep sending their key in the ``Authorization`` header.
"""
from __future__ import annotations

import re
import secrets
import uuid

from django.conf import settings

ACCOUNT = 'account'
PATH = '/api/v1/'
MAX_AGE = 365 * 86400  # as long as the CSRF cookie it needs; the key itself may end earlier
LIMIT = 8
_ENTRY = re.compile(r'mkv_[A-Za-z0-9_-]{8,200}\Z')
_tickets: dict[str, str] = {}


class NotConnected(Exception):
    """The page asks for a workspace that this browser has no key for."""


def cookie_name(request) -> str:
    """Cookies ignore ports, so two installations on one computer each get a name of their own."""
    port = re.search(r':(\d{1,5})\Z', request.META.get('HTTP_HOST', ''))
    return f'modelanvil_keys_{port[1] if port else 0}'


def entries(request) -> list[str]:
    found = request.COOKIES.get(cookie_name(request), '').split('.')
    return [entry for entry in dict.fromkeys(found) if _ENTRY.match(entry)][:LIMIT]


def chosen(request) -> str:
    """The key for this request, or '' when it is for the account's session or nobody."""
    from modelanvil.identity.models import ApiKey, hash_api_key
    wanted = request.META.get('HTTP_X_WORKSPACE', '')
    if wanted == ACCOUNT:
        return ''
    found = entries(request)
    if not wanted:
        return found[0] if found else ''
    try:
        tenant = uuid.UUID(wanted)
    except ValueError:
        raise NotConnected from None
    hashes = {hash_api_key(entry): entry for entry in found}
    match = ApiKey.objects.filter(secret_hash__in=hashes, tenant_id=tenant).values_list('secret_hash', flat=True).first()
    if match is None:
        raise NotConnected
    return hashes[match]


def usable(secret: str):
    """The key behind this secret if it still opens its workspace, or None."""
    from modelanvil.identity.models import ApiKey, Membership, hash_api_key
    key = ApiKey.objects.filter(secret_hash=hash_api_key(secret), is_active=True).select_related('tenant').first() if secret else None
    if key is None or key.is_expired() or not key.tenant.is_active():
        return None
    if key.created_by_id and not Membership.objects.filter(tenant=key.tenant, user=key.created_by, user__is_active=True).exists():
        return None
    return key


def save(request, response, found: list[str]) -> None:
    name = cookie_name(request)
    if not found:
        response.delete_cookie(name, path=PATH, samesite='Strict')
        return
    # The desktop app and a checkout serve plain HTTP on this computer, where some browsers drop a Secure cookie.
    plain = settings.DEBUG or settings.MODELANVIL_DESKTOP
    response.set_cookie(name, '.'.join(found[:LIMIT]), max_age=MAX_AGE, httponly=True, secure=request.is_secure() or not plain,
                        samesite='Strict', path=PATH)


def with_key(request, secret: str, tenant_id) -> list[str]:
    """This key first, then those of other workspaces. Keys that no longer work leave the list."""
    others = [entry for entry in entries(request) if entry != secret and (key := usable(entry)) and key.tenant_id != tenant_id]
    return [secret, *others]


def new_ticket(secret: str) -> str:
    """A code that signs one window in with this key, once, while this process runs."""
    ticket = secrets.token_urlsafe(32)
    _tickets[ticket] = secret
    return ticket


def use_ticket(ticket: str) -> str:
    return _tickets.pop(ticket, '')
