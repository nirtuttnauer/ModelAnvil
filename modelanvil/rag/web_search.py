"""Optional, pluggable web search for research sessions.

Off unless the installation owner configures ``MODELANVIL_WEB_SEARCH``. The provider's
origin must also be an approved acquisition origin for the project, so a project
administrator can turn search off in Privacy settings. Only the query the person typed
is sent; questions, history and documents never leave the installation.

Add a provider by subclassing ``Provider`` and registering it in ``PROVIDERS``.
"""
from __future__ import annotations

from html import unescape
from html.parser import HTMLParser
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from django.conf import settings

from modelanvil.core.privacy import PrivacyRefused, open_acquisition, origin, project_policy

MAX_QUERY_CHARACTERS = 400
MAX_RESULTS = 10
RESPONSE_BYTES = 1024**2
TIMEOUT_SECONDS = 8


class _Plain(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True); self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def plain(value, limit):
    """Search snippets often carry highlight markup; keep only bounded plain text."""
    if not isinstance(value, str):
        return ''
    parser = _Plain(); parser.feed(value); parser.close()
    return ' '.join(unescape(''.join(parser.parts)).split())[:limit]


class Provider:
    name = ''
    label = ''
    default_endpoint = ''
    requires_key = False

    def __init__(self, config):
        self.endpoint = (config.get('endpoint') or self.default_endpoint).rstrip('/')
        self.api_key = config.get('api_key') or ''

    def request(self, query, count):  # pragma: no cover - interface
        raise NotImplementedError

    def results(self, body):  # pragma: no cover - interface
        raise NotImplementedError


class SearxngProvider(Provider):
    """A self-hosted SearXNG instance with the JSON output format enabled."""
    name = 'searxng'
    label = 'SearXNG'

    def request(self, query, count):
        url = self.endpoint + '/search?' + urllib.parse.urlencode({'q': query, 'format': 'json', 'safesearch': 1})
        return urllib.request.Request(url, headers={'Accept': 'application/json', 'Accept-Encoding': 'identity',
                                                    'User-Agent': 'ModelAnvil-Research/1.0'})

    def results(self, body):
        return [{'title': row.get('title'), 'url': row.get('url'), 'snippet': row.get('content')}
                for row in body.get('results', []) if isinstance(row, dict)]


class BraveProvider(Provider):
    """The Brave Search API; needs an API key from the installation owner."""
    name = 'brave'
    label = 'Brave Search'
    default_endpoint = 'https://api.search.brave.com'
    requires_key = True

    def request(self, query, count):
        url = self.endpoint + '/res/v1/web/search?' + urllib.parse.urlencode({'q': query, 'count': count, 'safesearch': 'moderate'})
        return urllib.request.Request(url, headers={'Accept': 'application/json', 'Accept-Encoding': 'identity',
                                                    'User-Agent': 'ModelAnvil-Research/1.0', 'X-Subscription-Token': self.api_key})

    def results(self, body):
        rows = (body.get('web') or {}).get('results', []) if isinstance(body.get('web'), dict) else []
        return [{'title': row.get('title'), 'url': row.get('url'), 'snippet': row.get('description')}
                for row in rows if isinstance(row, dict)]


PROVIDERS = {provider.name: provider for provider in (SearxngProvider, BraveProvider)}


def configured():
    """Return the installed provider, or None when web search is not set up."""
    config = getattr(settings, 'MODELANVIL_WEB_SEARCH', None) or {}
    if not isinstance(config, dict) or config.get('provider') not in PROVIDERS:
        return None
    provider = PROVIDERS[config['provider']](config)
    if not provider.endpoint or (provider.requires_key and not provider.api_key):
        return None
    return provider


def status(tenant, project):
    """What the research UI may show; never includes credentials."""
    provider = configured()
    if provider is None:
        return {'available': False, 'provider': None, 'origin': None,
                'reason': 'Web search is off. The installation owner can set MODELANVIL_WEB_SEARCH to a SearXNG or Brave Search provider.'}
    try:
        destination = origin(provider.endpoint)
    except PrivacyRefused:
        return {'available': False, 'provider': provider.label, 'origin': None,
                'reason': 'The configured search endpoint must use HTTPS without embedded credentials.'}
    policy = project_policy(tenant, project)
    if policy['offline']:
        reason = 'This installation or project is offline, so web search is unavailable.'
    elif destination not in policy['acquisition_origins']:
        reason = f'Approve {destination} in Privacy settings to search with {provider.label}.'
    else:
        reason = ''
    return {'available': not reason, 'provider': provider.label, 'origin': destination, 'reason': reason or None,
            'sends': 'Only the search text you type is sent to the provider. Questions, history and documents stay local.'}


def search(query, *, count=5):
    """Run one bounded search and return normalized HTTPS results."""
    provider = configured()
    if provider is None:
        raise ValueError('Web search is not configured for this installation.')
    query = ' '.join(str(query).split())
    if not query or len(query) > MAX_QUERY_CHARACTERS:
        raise ValueError(f'Enter search text of 1–{MAX_QUERY_CHARACTERS} characters.')
    if not isinstance(count, int) or not 1 <= count <= MAX_RESULTS:
        raise ValueError(f'Request 1–{MAX_RESULTS} search results.')
    started = time.monotonic()
    try:
        with open_acquisition(provider.request(query, count), timeout=TIMEOUT_SECONDS) as response:
            if response.status != 200:
                raise ValueError('The search provider did not return results.')
            encoding = (response.headers.get('Content-Encoding') or 'identity').lower()
            if encoding != 'identity':
                raise ValueError('The search provider returned a compressed response.')
            raw = response.read(RESPONSE_BYTES + 1)
    except PrivacyRefused:
        raise
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise ValueError('The search provider could not be reached within its time limit.') from exc
    if len(raw) > RESPONSE_BYTES:
        raise ValueError('The search response exceeded 1 MiB.')
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        raise ValueError('The search provider returned invalid JSON.') from None
    if not isinstance(body, dict):
        raise ValueError('The search provider returned an unexpected response.')
    results, seen = [], set()
    for row in provider.results(body):
        url = row.get('url')
        if not isinstance(url, str) or len(url) > 2048 or url in seen:
            continue
        try:
            destination = origin(url)
        except PrivacyRefused:
            continue
        if not destination.startswith('https://') or re.search(r'[\s<>"]', url):
            continue
        seen.add(url)
        results.append({'rank': len(results) + 1, 'title': plain(row.get('title'), 180) or destination,
                        'url': url, 'origin': destination, 'snippet': plain(row.get('snippet'), 500)})
        if len(results) >= count:
            break
    return {'provider': provider.label, 'provider_origin': origin(provider.endpoint), 'query': query,
            'results': results, 'elapsed_seconds': round(time.monotonic() - started, 3)}
