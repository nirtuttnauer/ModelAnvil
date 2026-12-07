"""Keep a knowledge base in sync with a folder on the server.

The installation owner lists allowed folder roots in ``MODELANVIL_KNOWLEDGE_FOLDER_ROOTS``
(``{"name": "/absolute/path"}``). A knowledge base binds to a root name plus a relative
subfolder, so API callers can never point the server at arbitrary paths. Each sync stats
every supported file, hashes only files whose size or mtime changed, re-extracts files whose
content changed, marks removed files deleted, and builds a new index only when something
changed. ``manage.py sync_knowledge_folders --watch`` polls bound folders.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time

from django.conf import settings
from django.db import transaction
from django.utils import timezone
from rest_framework.exceptions import ValidationError as DRFValidationError

from modelanvil.rag.attachments import TEXT_EXTENSIONS, extract
from modelanvil.rag.ingestion import index_documents
from modelanvil.rag.models import KnowledgeFolder, SourceDocument

SUPPORTED_EXTENSIONS = frozenset(TEXT_EXTENSIONS | {'.pdf', '.docx'})
MAX_FILES = 500
MAX_DEPTH = 8
MAX_FILE_BYTES = 1024**2
MAX_RELATIVE_PATH = 400
SKIP_DIRECTORIES = frozenset({'node_modules', '__pycache__', 'venv', '.venv'})


def roots():
    configured = getattr(settings, 'MODELANVIL_KNOWLEDGE_FOLDER_ROOTS', None) or {}
    return {str(name): str(path) for name, path in configured.items()} if isinstance(configured, dict) else {}


def clean_relative(value):
    value = (value or '').strip().replace('\\', '/').strip('/')
    parts = [part for part in value.split('/') if part not in ('', '.')]
    if len(value) > 1024 or any(part == '..' or part.startswith('.') or '\x00' in part for part in parts):
        raise ValueError('Use a relative subfolder without "..", hidden folders or null bytes.')
    return '/'.join(parts)


def resolve(root, relative_path):
    """Return the absolute folder, refusing anything outside the configured root."""
    configured = roots()
    if root not in configured:
        raise ValueError('Choose a folder root that the installation owner configured.')
    try:
        base = Path(configured[root]).resolve(strict=True)
    except OSError:
        raise ValueError('The configured folder root is not available on this server.') from None
    target = base.joinpath(*clean_relative(relative_path).split('/')) if relative_path else base
    try:
        resolved = target.resolve(strict=True)
    except OSError:
        raise ValueError('That folder does not exist under the configured root.') from None
    if not resolved.is_relative_to(base) or not resolved.is_dir():
        raise ValueError('That path is not a folder inside the configured root.')
    return resolved


def scan(folder_path):
    """Stat supported files without following links or entering hidden folders."""
    files, skipped, pending = {}, {}, [(folder_path, 0)]
    while pending:
        directory, depth = pending.pop()
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith('.') or entry.is_symlink():
                continue
            relative = Path(entry.path).relative_to(folder_path).as_posix()
            if entry.is_dir(follow_symlinks=False):
                if entry.name in SKIP_DIRECTORIES:
                    continue
                if depth + 1 >= MAX_DEPTH:
                    skipped[relative + '/'] = f'Folder is deeper than {MAX_DEPTH} levels.'
                else:
                    pending.append((entry.path, depth + 1))
                continue
            if not entry.is_file(follow_symlinks=False) or Path(entry.name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            if len(relative) > MAX_RELATIVE_PATH:
                skipped[relative[:MAX_RELATIVE_PATH]] = 'Path is too long.'
                continue
            stat = entry.stat(follow_symlinks=False)
            if stat.st_size == 0:
                continue
            if stat.st_size > MAX_FILE_BYTES:
                skipped[relative] = 'File is larger than 1 MiB.'
                continue
            if len(files) >= MAX_FILES:
                skipped[relative] = f'Folder has more than {MAX_FILES} supported files.'
                continue
            files[relative] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    return files, skipped


def source_uri(folder, relative):
    return f'folder:{folder.folder_id}/{relative}'


def _latest(folder, relative):
    return (SourceDocument.all_objects.filter(knowledge_base_id=folder.knowledge_base_id, tenant_id=folder.tenant_id,
                                              source_uri=source_uri(folder, relative)).order_by('-revision_no').first())


def sync(folder, *, force=False):
    """Bring the knowledge base up to date with its folder. Returns the result summary."""
    started = time.monotonic()
    try:
        with transaction.atomic():
            folder = KnowledgeFolder.all_objects.select_for_update().get(pk=folder.pk)
            result = _sync_locked(folder, force=force)
    except (ValueError, DRFValidationError) as exc:
        message = '; '.join(str(v) for v in exc.detail.values()) if isinstance(getattr(exc, 'detail', None), dict) else str(getattr(exc, 'detail', exc))
        KnowledgeFolder.all_objects.filter(pk=folder.pk).update(last_error=message[:2000], last_checked_at=timezone.now())
        folder.refresh_from_db()
        raise ValueError(message) from None
    result['elapsed_seconds'] = round(time.monotonic() - started, 3)
    KnowledgeFolder.all_objects.filter(pk=folder.pk).update(last_result=result)
    folder.refresh_from_db()
    return result


def _sync_locked(folder, *, force):
    path = resolve(folder.root, folder.relative_path)
    files, skipped = scan(path)
    previous = folder.manifest or {}
    manifest, documents, extracted = {}, [], {}
    added, changed, unchanged = [], [], []
    for relative, stat in sorted(files.items()):
        old = previous.get(relative)
        same_stat = bool(old) and old.get('size') == stat['size'] and old.get('mtime_ns') == stat['mtime_ns']
        if not force and same_stat and old.get('state') == 'skipped':
            # Do not re-run a failed extraction every poll; retry once the file changes.
            manifest[relative] = old; skipped[relative] = old.get('reason', 'Not indexed.'); continue
        if (not force and old and old.get('state') == 'indexed' and old.get('size') == stat['size']
                and old.get('mtime_ns') == stat['mtime_ns']):
            manifest[relative] = old; unchanged.append(relative); continue
        try:
            raw = (path / relative).read_bytes()
        except OSError:
            skipped[relative] = 'File could not be read.'; continue
        if len(raw) > MAX_FILE_BYTES or not raw:
            skipped[relative] = 'File changed size while reading.'; continue
        digest = hashlib.sha256(raw).hexdigest()
        if not force and old and old.get('state') == 'indexed' and old.get('sha256') == digest:
            manifest[relative] = {**old, **stat}; unchanged.append(relative); continue
        try:
            text, metadata = extract(raw, relative)
        except ValueError as exc:
            skipped[relative] = str(exc)
            # A file that stops extracting leaves the index like a removed file (see removed below).
            manifest[relative] = {**stat, 'state': 'skipped', 'reason': str(exc)[:500]}
            continue
        manifest[relative] = {**stat, 'sha256': digest, 'state': 'indexed'}
        documents.append({'title': relative[:255], 'source_uri': source_uri(folder, relative), 'content': text})
        extracted[relative] = metadata
        (changed if old and old.get('state') == 'indexed' else added).append(relative)
    removed = sorted(relative for relative, old in previous.items()
                     if old.get('state') == 'indexed' and manifest.get(relative, {}).get('state') != 'indexed')
    for relative in removed:
        document = _latest(folder, relative)
        if document and not document.is_deleted:
            document.is_deleted = True; document.save(update_fields=['is_deleted', 'updated_at'])
    now = timezone.now()
    result = {'added': added, 'changed': changed, 'removed': removed, 'unchanged': len(unchanged),
              'skipped': dict(sorted(skipped.items())[:50]), 'skipped_count': len(skipped),
              'files': sum(1 for v in manifest.values() if v.get('state') == 'indexed'), 'index_built': False, 'index_id': str(folder.last_index.index_id) if folder.last_index_id else None}
    if documents or removed or folder.last_index_id is None or force:
        index = index_documents(folder.knowledge_base, documents, folder.chunk_size, folder.chunk_overlap)
        for relative, metadata in extracted.items():
            document = _latest(folder, relative)
            if document is not None:
                document.metadata = {'folder_sync': {'folder_id': str(folder.folder_id), 'root': folder.root,
                                                     'relative_path': relative, **metadata}}
                document.save(update_fields=['metadata', 'updated_at'])
        folder.last_index = index; folder.last_synced_at = now
        result.update(index_built=True, index_id=str(index.index_id), chunk_count=index.chunks_count)
    folder.manifest = manifest; folder.last_checked_at = now; folder.last_error = ''
    folder.save(update_fields=['manifest', 'last_index', 'last_synced_at', 'last_checked_at', 'last_error', 'updated_at'])
    return result


def describe(folder):
    return {'folder_id': str(folder.folder_id), 'knowledge_base_id': str(folder.knowledge_base.kb_id),
            'root': folder.root, 'relative_path': folder.relative_path, 'watch': folder.watch,
            'chunk_size': folder.chunk_size, 'chunk_overlap': folder.chunk_overlap,
            'file_count': sum(1 for v in (folder.manifest or {}).values() if v.get('state') == 'indexed'),
            'last_index_id': str(folder.last_index.index_id) if folder.last_index_id else None,
            'last_checked_at': folder.last_checked_at.isoformat() if folder.last_checked_at else None,
            'last_synced_at': folder.last_synced_at.isoformat() if folder.last_synced_at else None,
            'last_result': folder.last_result or {}, 'last_error': folder.last_error or None,
            'limits': {'files': MAX_FILES, 'file_bytes': MAX_FILE_BYTES, 'depth': MAX_DEPTH,
                       'extensions': sorted(SUPPORTED_EXTENSIONS), 'active_text_bytes': 2000000}}
