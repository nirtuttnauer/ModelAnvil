"""ModelAnvil's release version and the check for a newer release.

The version lives in the repository's one-line ``VERSION`` file. The desktop
app, the web app, the self-host package and the ``anvil`` CLI all carry the
same number; ``scripts/version.py check`` keeps them in step.

The update check asks the release feed (GitHub's "latest release" API by
default) for the newest published release. It only runs when someone asks
(the About panel, ``manage.py check_updates``), caches the answer, and is off
when ``MODELANVIL_OFFLINE=1`` or ``MODELANVIL_UPDATE_CHECK=0``. It sends no
identifying data: a plain GET with a generic user agent.
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION_FILE = ROOT / 'VERSION'
UNKNOWN = '0.0.0+unknown'
RELEASES_PAGE = 'https://github.com/nirtuttnauer/ModelAnvil/releases'
DEFAULT_FEED = 'https://api.github.com/repos/nirtuttnauer/ModelAnvil/releases/latest'
CACHE_SECONDS = 6 * 60 * 60
FAILURE_CACHE_SECONDS = 15 * 60
SEMVER = re.compile(r'^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$')


@lru_cache(maxsize=1)
def current_version() -> str:
    try:
        value = VERSION_FILE.read_text(encoding='utf-8').strip()
    except OSError:
        return UNKNOWN
    return value if SEMVER.match(value) else UNKNOWN


def parse(version: str):
    """A sortable key for a semantic version, or None if it isn't one.

    A pre-release (1.2.0-rc.1) sorts before its release (1.2.0).
    """
    match = SEMVER.match((version or '').strip())
    if not match:
        return None
    major, minor, patch, pre = match.groups()
    pre_key = tuple((0, int(part)) if part.isdigit() else (1, part) for part in pre.split('.')) if pre else None
    # Releases sort after every pre-release of the same version.
    return (int(major), int(minor), int(patch), (0, pre_key) if pre_key else (1, ()))


def is_newer(candidate: str, current: str) -> bool:
    a, b = parse(candidate), parse(current)
    return bool(a and b and a > b)


_lock = threading.Lock()
_cache: dict = {}


def _enabled() -> tuple[bool, str]:
    from django.conf import settings
    if getattr(settings, 'MODELANVIL_OFFLINE', False):
        return False, 'offline'
    if not getattr(settings, 'MODELANVIL_UPDATE_CHECK', True):
        return False, 'disabled'
    return True, ''


def _fetch(feed: str, timeout: float) -> dict:
    request = urllib.request.Request(feed, headers={'Accept': 'application/vnd.github+json', 'User-Agent': 'ModelAnvil-update-check'})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https feed from settings
        payload = json.loads(response.read(512 * 1024))
    if not isinstance(payload, dict):
        raise ValueError('release feed did not return an object')
    return payload


def _summarize(payload: dict) -> dict:
    tag = str(payload.get('tag_name') or payload.get('version') or '')
    latest = tag[len('desktop-v'):] if tag.startswith('desktop-v') else tag.lstrip('v')
    if not parse(latest):
        raise ValueError('release feed has no semantic version')
    notes = str(payload.get('body') or payload.get('notes') or '')
    return {'latest': latest, 'release_url': str(payload.get('html_url') or f'{RELEASES_PAGE}/tag/{tag}'),
            'published_at': payload.get('published_at') or payload.get('pub_date'), 'notes': notes[:4000]}


def update_status(*, force: bool = False, fetch=None, now=None, cached_only: bool = False) -> dict:
    """What version is running and whether a newer release is out.

    ``cached_only`` answers from the last check without contacting the feed (for the workspace banner,
    which loads on every page: the feed is only asked when someone checks).
    """
    current = current_version()
    base = {'current': current, 'releases_url': RELEASES_PAGE}
    enabled, reason = _enabled()
    if not enabled:
        return {**base, 'checked': False, 'reason': reason, 'latest': None, 'update_available': False}
    from django.conf import settings
    feed = getattr(settings, 'MODELANVIL_UPDATE_FEED', '') or DEFAULT_FEED
    if not feed.startswith('https://'):
        return {**base, 'checked': False, 'reason': 'insecure_feed', 'latest': None, 'update_available': False}
    clock = now or time.time
    with _lock:
        cached = _cache.get(feed)
        if cached and not force and (cached_only or clock() < cached['expires']):
            result = dict(cached['result'])
        elif cached_only:
            result = {'checked': False, 'reason': 'not_checked', 'latest': None}
        else:
            try:
                summary = _summarize((fetch or _fetch)(feed, 5.0))
                result = {'checked': True, 'reason': '', **summary}
                ttl = CACHE_SECONDS
            except (OSError, ValueError, urllib.error.URLError) as exc:
                result = {'checked': False, 'reason': 'unreachable', 'latest': None, 'error': type(exc).__name__}
                ttl = FAILURE_CACHE_SECONDS
            result['checked_at'] = int(clock())
            _cache[feed] = {'result': result, 'expires': clock() + ttl}
    result.update(base)
    result['update_available'] = bool(result.get('latest')) and is_newer(result['latest'], current)
    return result


def clear_cache() -> None:
    with _lock:
        _cache.clear()
    current_version.cache_clear()
