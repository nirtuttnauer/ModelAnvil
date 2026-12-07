"""Bring a Hugging Face dataset file into Data Lab: inspect a pinned revision, fetch one bounded file, hand it to the import form."""
from __future__ import annotations

import io
import json
import re
import tempfile
from pathlib import Path

from modelanvil.core.privacy import PrivacyRefused
from modelanvil.data.source_import import MAX_BYTES, MAX_ROWS

FORMATS = {'.jsonl': 'jsonl', '.json': 'json', '.csv': 'csv', '.parquet': 'parquet'}
PARQUET_MAX_BYTES = 64 * 1024 * 1024
MAX_FILES = 300
REPO = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$')
REVISION = re.compile(r'^[a-f0-9]{40}$')
SPLITS = ('train', 'validation', 'test')


def dataset_id(value):
    value = value.strip() if isinstance(value, str) else ''
    if not REPO.match(value) or '..' in value:
        raise ValueError('Enter a Hugging Face dataset as owner/name.')
    return value


def _file_format(name):
    return FORMATS.get(Path(name).suffix.lower())


def _filename_ok(name):
    return isinstance(name, str) and 0 < len(name) <= 300 and not name.startswith('/') and '..' not in name.split('/') \
        and '\\' not in name and _file_format(name) is not None


def _limit(fmt):
    return PARQUET_MAX_BYTES if fmt == 'parquet' else MAX_BYTES


def _split_of(name):
    lowered = name.lower()
    return next((split for split in SPLITS if re.search(rf'(^|[/_.-]){split}([/_.-]|$)', lowered)), None)


def _client(tenant, project):
    from modelanvil.runners import model_catalog
    return model_catalog.hub_client(tenant, project)


def inspect_dataset(repo, tenant, project):
    from modelanvil.core.privacy import acquisition_scope
    with acquisition_scope(tenant, project):
        return _inspect(dataset_id(repo), tenant, project)


def _inspect(repo, tenant, project):
    from modelanvil.runners.model_catalog import _hub_failure
    try:
        info = _client(tenant, project).dataset_info(repo, files_metadata=True, timeout=15)
    except PrivacyRefused:
        raise
    except Exception as exc:
        message = _hub_failure(exc, tenant, project, 'Dataset details are unavailable; check the name, Hub access and connectivity.')
        raise ValueError(message.replace('This model', 'This dataset').replace('Model not found', 'Dataset not found')) from exc
    files = []
    for item in (info.siblings or [])[:2000]:
        name, size = item.rfilename, item.size if type(item.size) is int else None
        fmt = _file_format(name)
        if not fmt or not _filename_ok(name):
            continue
        too_big = size is not None and size > _limit(fmt)
        files.append({'filename': name, 'byte_size': size, 'format': fmt, 'split': _split_of(name),
                      'importable': not too_big, 'converted': fmt == 'parquet',
                      'reason': f'Larger than the {_limit(fmt) // 2**20} MiB import limit' if too_big else None})
    files.sort(key=lambda f: (not f['importable'], {'train': 0, None: 1, 'validation': 2, 'test': 3}[f['split']], f['format'] == 'parquet', f['filename']))
    card = info.card_data or {}
    card = card if isinstance(card, dict) else getattr(card, 'to_dict', dict)()
    license_value = card.get('license')
    license_value = license_value[0] if isinstance(license_value, list) and license_value else license_value
    modified = getattr(info, 'last_modified', None)
    return {'repo_id': info.id, 'revision': info.sha, 'license': license_value if isinstance(license_value, str) else None,
            'pretty_name': card.get('pretty_name') if isinstance(card.get('pretty_name'), str) else None,
            'gated': bool(info.gated), 'private': bool(getattr(info, 'private', False)),
            'downloads': getattr(info, 'downloads', None), 'likes': getattr(info, 'likes', None),
            'tags': [t for t in (info.tags or []) if isinstance(t, str) and ':' not in t][:16],
            'last_modified': modified.isoformat() if hasattr(modified, 'isoformat') else None,
            'files': files[:MAX_FILES], 'file_count': len(files), 'max_bytes': MAX_BYTES, 'max_rows': MAX_ROWS}


def fetch_dataset_file(repo, revision, filename, tenant, project):
    """One file at a pinned commit, bounded. Parquet becomes JSONL (first MAX_ROWS rows) so the normal import reads it."""
    from modelanvil.core.privacy import acquisition_scope
    repo = dataset_id(repo)
    if not isinstance(revision, str) or not REVISION.match(revision):
        raise ValueError('Choose a dataset version pinned to a commit.')
    if not _filename_ok(filename):
        raise ValueError('Choose a JSONL, JSON, CSV or Parquet file from this dataset.')
    fmt = _file_format(filename)
    with acquisition_scope(tenant, project):
        client = _client(tenant, project)
        try:
            meta = next(iter(client.get_paths_info(repo, [filename], repo_type='dataset', revision=revision)), None)
        except PrivacyRefused:
            raise
        except Exception as exc:
            raise ValueError('That file is unavailable at this version.') from exc
        size = getattr(meta, 'size', None)
        if meta is None or type(size) is not int:
            raise ValueError('That file is unavailable at this version.')
        if size > _limit(fmt):
            raise ValueError(f'That file is larger than the {_limit(fmt) // 2**20} MiB import limit. Pick a smaller split or shard.')
        with tempfile.TemporaryDirectory(prefix='modelanvil-hub-dataset-') as folder:
            try:
                path = client.hf_hub_download(repo, filename, repo_type='dataset', revision=revision, local_dir=folder)
            except PrivacyRefused:
                raise
            except Exception as exc:
                raise ValueError('Downloading that file failed; check Hub access and try again.') from exc
            raw = Path(path).read_bytes()
    if len(raw) != size:
        raise ValueError('The downloaded file did not match its listed size; try again.')
    stem = Path(filename).name
    if fmt == 'parquet':
        raw, stem, fmt = _parquet_to_jsonl(raw), Path(filename).with_suffix('.jsonl').name, 'jsonl'
    if len(raw) > MAX_BYTES:
        raise ValueError(f'That file is larger than the {MAX_BYTES // 2**20} MiB import limit.')
    return {'content': raw, 'filename': stem, 'format': fmt}


def _parquet_to_jsonl(raw):
    import pyarrow.parquet as pq
    try:
        table = pq.ParquetFile(io.BytesIO(raw))
    except Exception as exc:
        raise ValueError('That Parquet file could not be read.') from exc
    out, rows = io.BytesIO(), 0
    for batch in table.iter_batches(batch_size=1000):
        for row in batch.to_pylist():
            line = json.dumps(row, ensure_ascii=False, default=str, allow_nan=False).encode() + b'\n'
            if out.tell() + len(line) > MAX_BYTES:
                return out.getvalue()
            out.write(line); rows += 1
            if rows >= MAX_ROWS:
                return out.getvalue()
    return out.getvalue()
