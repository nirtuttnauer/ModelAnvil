"""A project's Hugging Face account: verify a token once, keep it encrypted, and never hand it back."""
from __future__ import annotations

import base64
import hashlib

from django.conf import settings
from django.utils import timezone

from modelanvil.core.installation_secrets import sealing_material
from modelanvil.core.privacy import PrivacyRefused


def _fernet(secret=None):
    from cryptography.fernet import Fernet
    secret = secret or sealing_material()
    key = hashlib.sha256(b'modelanvil.hub-credential.v1:' + secret.encode()).digest()
    return Fernet(base64.urlsafe_b64encode(key))


def encrypt_token(token):
    return _fernet().encrypt(token.encode()).decode()


def decrypt_token(ciphertext):
    """The stored token, or None when the encryption key changed since it was saved."""
    from cryptography.fernet import InvalidToken
    try:
        return _fernet().decrypt(ciphertext.encode()).decode()
    except (InvalidToken, ValueError):
        return None


def stored_token(tenant, project):
    from django.core.exceptions import ValidationError
    from modelanvil.runners.models import HubCredential
    try:
        credential = HubCredential.all_objects.filter(tenant_id=tenant, project_id=project).first() if tenant and project else None
    except (ValidationError, ValueError):
        return None
    return decrypt_token(credential.token_ciphertext) if credential else None


def _check_token_text(token):
    if not isinstance(token, str):
        raise ValueError('Paste a Hugging Face access token.')
    token = token.strip()
    if not token.startswith('hf_') or not 8 <= len(token) <= 200 or not token.isascii() or any(c.isspace() for c in token):
        raise ValueError('That does not look like a Hugging Face access token. Tokens start with hf_.')
    return token


def verify_token(token, tenant, project):
    """Ask Hugging Face who the token belongs to, through the project's guarded Hub client."""
    from modelanvil.core.privacy import acquisition_scope, install_hub_guard, require_destination
    token = _check_token_text(token)
    with acquisition_scope(tenant, project):
        require_destination('https://huggingface.co')
        install_hub_guard()
        from huggingface_hub import HfApi
        try:
            info = HfApi(endpoint='https://huggingface.co', token=token, library_name='modelanvil').whoami()
        except PrivacyRefused:
            raise
        except Exception as exc:
            raise ValueError('Hugging Face did not accept this token. Check it is copied in full and has not been revoked.') from exc
    access = ((info.get('auth') or {}).get('accessToken') or {}) if isinstance(info, dict) else {}
    orgs = [o.get('name') for o in (info.get('orgs') or []) if isinstance(o, dict) and isinstance(o.get('name'), str)][:50]
    return {'username': str(info.get('name') or '')[:120], 'token_name': str(access.get('displayName') or '')[:120],
            'token_role': str(access.get('role') or '')[:40], 'organizations': orgs}


def connect(tenant, project, token, actor):
    from modelanvil.runners.models import HubCredential
    token = _check_token_text(token)
    identity = verify_token(token, tenant, project)
    credential, _ = HubCredential.all_objects.update_or_create(tenant_id=tenant, project_id=project, defaults={
        'token_ciphertext': encrypt_token(token), 'token_hint': token[-4:], 'connected_by': str(actor or '')[:200],
        'verified_at': timezone.now(), **identity})
    return credential


def disconnect(tenant, project):
    from modelanvil.runners.models import HubCredential
    return HubCredential.all_objects.filter(tenant_id=tenant, project_id=project).delete()[0] > 0


def status(tenant, project):
    """What the UI may show: who is connected and how, never the token."""
    from modelanvil.runners.models import HubCredential
    environment = bool(getattr(settings, 'MODELANVIL_HUB_TOKENS', {}).get(f'{tenant}:{project}'))
    credential = HubCredential.all_objects.filter(tenant_id=tenant, project_id=project).first()
    base = {'connected': environment, 'source': 'environment' if environment else None, 'username': None, 'organizations': [],
            'token_name': None, 'token_role': None, 'token_hint': None, 'verified_at': None, 'needs_reconnect': False,
            'can_manage': True}
    if credential and not environment:
        usable = decrypt_token(credential.token_ciphertext) is not None
        base.update(connected=usable, source='project', username=credential.username or None, organizations=credential.organizations,
                    token_name=credential.token_name or None, token_role=credential.token_role or None, token_hint=credential.token_hint,
                    verified_at=credential.verified_at.isoformat() if credential.verified_at else None, needs_reconnect=not usable)
    if environment:
        base['can_manage'] = False
    return base


ACCOUNT_MODELS_LIMIT = 60


def account_models(tenant, project):
    """Models owned by the connected account and its organizations, newest first, including private ones."""
    from modelanvil.core.privacy import acquisition_scope
    from modelanvil.runners.models import HubCredential
    from modelanvil.runners import model_catalog
    credential = HubCredential.all_objects.filter(tenant_id=tenant, project_id=project).first()
    if not credential or not credential.username or decrypt_token(credential.token_ciphertext) is None:
        raise ValueError('Connect a Hugging Face account to list your models.')
    owners = [credential.username, *[o for o in credential.organizations if o != credential.username]][:11]
    rows, failed = [], []
    with acquisition_scope(tenant, project):
        client = model_catalog.hub_client(tenant, project)
        for owner in owners:
            try:
                found = client.list_models(author=owner, expand=model_catalog.HUB_EXPAND, sort='last_modified', limit=ACCOUNT_MODELS_LIMIT)
                rows.extend({**model_catalog.hub_row(m), 'owner': owner} for m in found)
            except PrivacyRefused:
                raise
            except Exception:
                failed.append(owner)
    if failed and not rows:
        raise ValueError('Your models are unavailable; check Hub access and connectivity.')
    rows.sort(key=lambda row: row.get('last_modified') or '', reverse=True)
    return {'owners': owners, 'unavailable': failed, 'results': rows[:ACCOUNT_MODELS_LIMIT * 2]}
