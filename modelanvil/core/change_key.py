"""Change the key that protects saved connections, without losing one.

Where ModelAnvil keeps its own keys (the desktop app, a checkout), :func:`change` does everything:

1. The present signing seeds are written down, so passports keep their identity when the main secret changes.
2. A new key is written beside the old one. From here on values are sealed with the new key and opened with either.
3. Every saved value is sealed again, one at a time.
4. The old key is dropped and the main secret is replaced.

It can be stopped anywhere. Until step 4 the file says a change is under way, and the next run carries on with the same new key.

Where an operator's settings hold the keys, step 2 and 4 are theirs (deploy/selfhost/modelanvil.py does them) and :func:`change`
does step 3. Nothing here returns, prints or logs a key or a saved value.
"""
from __future__ import annotations

import base64
import os
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from modelanvil.core import installation_keys, sealing
from modelanvil.core.installation_secrets import PUBLIC_DEFAULTS, SECRET_FILE, sealing_material

MOVED, CURRENT, FAILED, BUSY = 'moved', 'current', 'failed', 'busy'
PASSES = 5


class ChangeRunning(RuntimeError):
    pass


@dataclass
class Value:
    """One saved credential. ``replace`` stores new ciphertext only if the old is still there, and says whether it did."""
    kind: str
    name: str
    sealed: str
    purpose: str
    scope: tuple
    replace: Callable[[str], bool]


@dataclass
class Report:
    connections: list[dict] = field(default_factory=list)  # {'kind', 'name', 'result'}, and 'example' where that opens it
    dry_run: bool = False
    finished: bool = False  # the old key is no longer needed
    own_keys: bool = False  # ModelAnvil keeps the keys itself
    changed: bool = False   # there is a new key
    restart: bool = False   # the main secret was replaced; running programs still use the old one
    identity: dict | None = None  # {'from', 'to'}: a new passport identity

    def count(self, result: str) -> int:
        return sum(row['result'] == result for row in self.connections)

    def as_json(self) -> dict:
        return {'connections': self.connections, 'dry_run': self.dry_run, 'finished': self.finished, 'own_keys': self.own_keys,
                'changed': self.changed, 'restart': self.restart, 'identity': self.identity,
                **{name: self.count(name) for name in (MOVED, CURRENT, FAILED, BUSY)}}


def stores() -> tuple:
    """Every saved sign-in in the database: what it is, its rows, the encrypted column, its purpose, its name."""
    from modelanvil.agent_access.models import RemoteMcpServer
    from modelanvil.compute.models import HomeComputer
    from modelanvil.runners.models import HubCredential, OpenCodeCredential, SelfImprovementPolicy
    box = sealing.TOOL_SERVER
    return (
        ('Hugging Face account', HubCredential.all_objects, 'token_ciphertext', sealing.HUB_ACCOUNT, lambda row: row.username),
        ('OpenCode key', OpenCodeCredential.all_objects, 'key_ciphertext', sealing.OPENCODE_KEY, lambda row: ''),
        ('Connected tool server', RemoteMcpServer.objects, 'sealed', box, lambda row: row.name),
        ('Home computer', HomeComputer.all_objects, 'sealed_token', box, lambda row: row.name),
        ('Self-improvement schedule', SelfImprovementPolicy.all_objects, 'sealed_key', box, lambda row: ''),
    )


def _rows() -> Iterator[Value]:
    for kind, rows, column, purpose, name in stores():
        for row in rows.exclude(**{column: ''}).order_by('pk').iterator():
            sealed = getattr(row, column)
            scope = (row.tenant_id, row.project_id) if purpose == sealing.OPENCODE_KEY else ()

            def replace(text, rows=rows, pk=row.pk, column=column, sealed=sealed):
                # Not when a person or a token refresh saved something newer meanwhile.
                return rows.filter(pk=pk, **{column: sealed}).update(**{column: text}) == 1
            yield Value(kind, name(row) or '', sealed, purpose, scope, replace)


def values() -> Iterator[Value]:
    from django.conf import settings
    yield from _rows()
    if settings.MODELANVIL_DESKTOP:
        from modelanvil import desktop_backups
        if sealed := desktop_backups.sealed_key():
            yield Value('Weekly backup password', '', sealed, sealing.TOOL_SERVER, (), lambda text: desktop_backups.replace_sealed_key(sealed, text))


def example_materials() -> list[str]:
    """What opens values from before an installation had a secret of its own. ``replace_example_secret`` moves those."""
    from django.conf import settings
    materials = sorted(PUBLIC_DEFAULTS)
    # OpenCode keys had a random file of their own while the main secret was an example value.
    try:
        materials.append((settings.MODELANVIL_HOME / 'storage' / 'opencode-sealing-key').read_text().strip())
    except OSError:
        pass
    return [material for material in materials if material]


def reseal(materials: list[str], *, dry_run: bool = False, keep: bool = False) -> list[dict]:
    """Seal every saved value with the current key. ``materials`` open the ones that it does not open yet.

    ``keep`` leaves alone what still opens with an earlier key of this installation: that is not this caller's change."""
    from django.db import DatabaseError
    current, found = [sealing_material(), *(sealing.earlier_materials() if keep else [])], []
    for value in values():
        if sealing.unseal_with(current, value.purpose, value.sealed, value.scope) is not None:
            result = CURRENT
        elif (text := sealing.unseal_with(materials, value.purpose, value.sealed, value.scope)) is None:
            result = FAILED
        elif dry_run:
            result = MOVED
        else:
            try:
                result = MOVED if value.replace(sealing.seal(value.purpose, text, value.scope)) else BUSY
            except (DatabaseError, OSError):
                result = BUSY
        found.append({'kind': value.kind, 'name': value.name, 'result': result})
        if result == FAILED and sealing.unseal_with(example_materials(), value.purpose, value.sealed, value.scope) is not None:
            found[-1]['example'] = True
    return found


def _seed(settings_name: str, derived: Callable[[], bytes]) -> str:
    from django.conf import settings
    return '' if getattr(settings, settings_name) else base64.b64encode(derived()).decode()


def _begin() -> None:
    """Steps 1 and 2, in one write."""
    from modelanvil.compute.remote_gpu_control import checkpoint_private_key
    from modelanvil.runners import passport
    keys = installation_keys.read()
    seeds = {'passport': _seed('MODELANVIL_PASSPORT_SIGNING_KEY', passport.seed),
             'checkpoint': _seed('MODELANVIL_CHECKPOINT_SIGNING_KEY', checkpoint_private_key)}
    seeds = {name: seed for name, seed in seeds.items() if seed}
    installation_keys.write({**keys, **seeds, 'earlier': [sealing_material()], 'connections': installation_keys.new_key()})


def _end() -> None:
    """Step 4. Running programs keep the old main secret until they start again."""
    from django.conf import settings
    keys = installation_keys.read()
    installation_keys.write({**keys, 'earlier': []})
    installation_keys.write_private(settings.MODELANVIL_KEYS_FILE.with_name(SECRET_FILE), installation_keys.new_key())


def new_identity() -> dict:
    """Sign passports with a new key from now on, and say so in every workspace's history."""
    from django.db import transaction

    from modelanvil.runners import passport
    before, seed = passport.issuer_key()['key_id'], base64.b64encode(os.urandom(32)).decode()
    with transaction.atomic():  # the record and the new key belong together
        change = passport.record_identity_change(before, passport.key_id_of(seed))
        installation_keys.write({**installation_keys.read(), 'passport': seed})
    return change


def under_way() -> bool:
    return bool(installation_keys.read().get('earlier'))


def restart_needed() -> bool:
    """Whether this program still runs with the main secret from before a change."""
    from django.conf import settings
    if settings.MODELANVIL_KEYS_FILE is None:
        return False
    try:
        return settings.MODELANVIL_KEYS_FILE.with_name(SECRET_FILE).read_text(encoding='utf-8').strip() != settings.SECRET_KEY
    except OSError:
        return False


def own_keys() -> bool:
    """Whether ModelAnvil may change the key by itself."""
    from django.conf import settings
    return settings.MODELANVIL_KEYS_FILE is not None and not settings.MODELANVIL_SECRETS_KEY


@contextmanager
def alone():
    """Hold this while the installation's own keys must stay as they are: during a change, and during a backup, which copies the
    database first and the keys last. Where the operator holds the keys there is nothing to guard."""
    from django.conf import settings

    from modelanvil.runners.disk_space import _try_lock
    if settings.MODELANVIL_KEYS_FILE is None:
        yield
        return
    path = settings.MODELANVIL_KEYS_FILE
    descriptor = os.open(path.with_name(f'{path.name}.lock'), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if not _try_lock(descriptor):
            raise ChangeRunning('A backup or another key change is running. Try again when it has finished.')
        yield
    finally:
        os.close(descriptor)  # which also lets go of the lock, as does a crash


def change(*, dry_run: bool = False, identity: bool = False, settle: float = 1.0) -> Report:
    """See the top of this file. ``identity`` also gives passports a new signing key, for when the old one may have leaked."""
    from django.conf import settings
    if identity and (settings.MODELANVIL_PASSPORT_SIGNING_KEY or settings.MODELANVIL_KEYS_FILE is None):
        raise ValueError('The passport signing key comes from this installation\'s settings. Change MODELANVIL_PASSPORT_SIGNING_KEY there.')
    if dry_run:
        return _change(True, False, 0)
    with alone():
        return _change(dry_run, identity, settle)


def _change(dry_run: bool, identity: bool, settle: float) -> Report:
    from django.conf import settings

    from modelanvil.runners import passport
    report = Report(dry_run=dry_run, own_keys=own_keys())
    if dry_run:
        report.connections = reseal(sealing.earlier_materials(), dry_run=True)
        if report.own_keys and not under_way():  # everything that opens now would move to the new key
            for row in report.connections:
                row['result'] = MOVED if row['result'] == CURRENT else row['result']
        return report
    if report.own_keys and not under_way():
        _begin()
    report.changed = report.own_keys
    report.connections = reseal(sealing.earlier_materials())
    # Whatever was being saved with the old key while the values were read is in the database a moment later.
    late = True
    for _ in range(PASSES):
        if not late:
            break
        time.sleep(settle)
        again = reseal(sealing.earlier_materials())
        late = any(row['result'] in (MOVED, BUSY) for row in again)
        moved = Counter((row['kind'], row['name']) for row in report.connections if row['result'] == MOVED)
        for row in again:
            who = (row['kind'], row['name'])
            if row['result'] == CURRENT and moved[who]:
                moved[who] -= 1
                row['result'] = MOVED  # by an earlier pass of this change
        report.connections = again
    report.finished = not late
    if report.own_keys and report.finished:
        _end()
        report.restart = True
    if identity:
        report.identity = new_identity()
    elif old := settings.MODELANVIL_OLD_PASSPORT_SIGNING_KEY:
        report.identity = passport.record_identity_change(passport.key_id_of(old))
    return report
