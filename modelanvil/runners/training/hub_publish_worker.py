"""Upload one staged model folder to one Hugging Face repository, in a separate process with a request allowlist."""
import json
from pathlib import Path
import re
import signal
import sys
from urllib.parse import urlsplit

HUB = 'https://huggingface.co'
MAX_BYTES = 20 * 1024**3


class Refused(ValueError):
    pass


def make_guard(repo, origins=()):
    """The request hook: Hub calls only to create the repo and add files; storage uploads never carry the token."""
    allowed_posts = {'/api/repos/create', f'/api/models/{repo}/preupload/main', f'/api/models/{repo}/commit/main'}
    allowed_prefixes = (f'/{repo}.git/info/lfs/', '/api/complete_multipart')
    extra = {o.rstrip('/') for o in origins if isinstance(o, str) and o.startswith('https://')}

    def storage(origin, host):
        # LFS bytes go to the Hub's presigned storage (its own subdomains or its S3 buckets), or an installed extra origin.
        return (origin in extra or host.endswith('.huggingface.co') or host.endswith('.hf.co')
                or re.fullmatch(r'hf-hub-lfs[a-z0-9.-]*\.s3[a-z0-9.-]*\.amazonaws\.com', host) is not None)

    def guard(http_request):
        address = urlsplit(str(http_request.url))
        origin = f'{address.scheme}://{address.netloc}'
        if address.scheme != 'https' or address.username or address.password:
            raise Refused('Publication destination is not allowed.')
        http_request.headers.pop('Cookie', None)
        if origin != HUB:
            # Storage uploads use presigned URLs from the Hub; never send the token there.
            http_request.headers.pop('Authorization', None)
            if not storage(origin, address.hostname or '') or http_request.method not in {'GET', 'HEAD', 'PUT', 'POST'}:
                raise Refused('Publication destination is not allowed.')
        elif http_request.method not in {'GET', 'HEAD'} and (http_request.method != 'POST' or not (
                address.path in allowed_posts or address.path.startswith(allowed_prefixes))):
            raise Refused('Publication may only create the repository and add files.')
        if http_request.method == 'POST' and address.path == '/api/repos/create':
            try:
                body = json.loads(http_request.read() or b'{}')
            except ValueError:
                body = {}
            owner, name = repo.split('/')
            if body.get('name') != name or body.get('organization', owner) != owner or body.get('type', 'model') != 'model':
                raise Refused('Publication may only create the requested repository.')

    return guard


def publish(request):
    from huggingface_hub import HfApi, set_client_factory
    import httpx
    folder, repo, token, private = Path(request['path']), request['repo_id'], request['token'], request['private'] is True
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', repo) or '..' in repo or not token:
        raise Refused('Invalid repository or credential.')
    files = sorted(p for p in folder.iterdir() if p.is_file())
    if not files or sum(p.stat().st_size for p in files) > MAX_BYTES or any(p.is_symlink() for p in folder.iterdir()):
        raise Refused('The staged model folder is empty or too large.')
    guard = make_guard(repo, request.get('origins', []))
    set_client_factory(lambda: httpx.Client(trust_env=True, follow_redirects=False, timeout=120, event_hooks={'request': [guard]}))
    api = HfApi(endpoint=HUB, token=token, library_name='modelanvil')
    who = api.whoami()
    role = ((who.get('auth') or {}).get('accessToken') or {}).get('role')
    if role not in {'write', 'fineGrained'}:
        raise Refused('The connected token cannot write. Reconnect with a write or fine-grained token.')
    owners = {who.get('name'), *[o.get('name') for o in who.get('orgs') or [] if isinstance(o, dict)]}
    if repo.split('/')[0] not in owners:
        raise Refused('The connected account cannot publish to that owner.')
    created = False
    try:
        info = api.model_info(repo)
    except Exception as exc:
        from huggingface_hub.errors import RepositoryNotFoundError
        if not isinstance(exc, RepositoryNotFoundError):
            raise
        api.create_repo(repo, repo_type='model', private=private, exist_ok=False)
        created, info = True, api.model_info(repo)
    if private and info.private is not True:
        raise Refused('That repository already exists and is public. Choose another name, or publish publicly.')
    commit = api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type='model', revision='main',
                               parent_commit=None if created else info.sha, commit_message=request['message'][:200])
    revision = commit.oid
    if not re.fullmatch('[a-f0-9]{40}', revision or ''):
        raise Refused('Hugging Face returned no commit for the upload.')
    remote = {f.path: f.size for f in api.get_paths_info(repo, [p.name for p in files], revision=revision)}
    if any(remote.get(p.name) != p.stat().st_size for p in files):
        raise Refused('The published commit does not contain every file.')
    return {'repo_id': repo, 'revision': revision, 'url': f'{HUB}/{repo}', 'private': bool(info.private), 'created': created,
            'files': [{'name': p.name, 'byte_size': p.stat().st_size} for p in files]}


if __name__ == '__main__':
    signal.alarm(1800)
    try:
        print(json.dumps(publish(json.loads(sys.stdin.read(65537)))))
    except Refused as exc:
        print(f'Refused: {exc}', file=sys.stderr)
        sys.exit(1)
    except Exception:
        # SDK errors may contain request headers or signed URLs; never echo them.
        print('Publication failed.', file=sys.stderr)
        sys.exit(1)
