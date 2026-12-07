# Folder-synced knowledge bases

A knowledge base can follow a folder on the server. Supported files are indexed, and when files change only those files are read again and a new index revision is built. Removed files leave the next index. Older index revisions keep their exact membership, as with every other import.

## Enable it

The installation owner lists the folders knowledge bases may use:

```sh
MODELANVIL_KNOWLEDGE_FOLDER_ROOTS='{"handbook": "/srv/docs/handbook", "notes": "/home/me/notes"}'
```

Empty (the default) turns folder sync off. API callers choose a root by name plus an optional relative subfolder, so they can never point the server at other paths. The resolved folder must stay inside its root: `..`, hidden folders and links that leave the root are refused, and absolute paths are never returned by the API.

## Link, sync and unlink

In RAG → Sync from a folder, pick a knowledge base, a root and an optional subfolder. Linking or changing a folder needs the Admin role; syncing a linked folder needs Engineer. Manage a folder from the knowledge base's own project.

| Operation | Request |
|---|---|
| List allowed roots | `GET /api/v1/knowledge-bases/folder-roots/` |
| Read binding and last result | `GET /api/v1/knowledge-bases/{id}/folder/` |
| Link or change folder, then sync | `POST .../folder/` with `root`, optional `path`, `chunk_size`, `chunk_overlap`, `watch` |
| Sync now | `POST .../folder/sync/`, optional `{"force": true}` to re-extract every file |
| Stop syncing | `POST .../folder/unlink/` (documents and indexes stay) |

Linking a different folder marks the old folder's documents deleted, so the next index contains only the new folder. Changing chunk settings rebuilds the index with the new recipe.

## Watching for changes

```sh
python manage.py sync_knowledge_folders --watch --interval 10
```

Each pass visits every binding with `watch` on. It stats files and hashes only those whose size or modification time changed; a touched file with identical bytes is not re-indexed. If nothing was added, changed or removed, no index is built. `--folder UUID` syncs one binding (even with watch off) and `--force` re-extracts everything once. Run the command under your process supervisor next to the API; it prints one JSON line per folder that produced a new index or an error.

## What is indexed

- UTF-8 text and code (`.txt`, `.md`, `.py`, `.ts`, `.json`, `.csv`, `.yaml` and the other research attachment types), embedded-text PDF and DOCX, using the same extractors as research attachments.
- Hidden files and folders, links, `node_modules`, `__pycache__`, `venv`/`.venv`, empty files and unsupported types are ignored.
- Limits: 500 files, 1 MiB per file, 8 folder levels and the existing 2 MB of active text and 10,000 chunks per index.

Files over a limit or that fail extraction are listed under skipped with a reason. A failed extraction is not retried until the file changes. If a sync would exceed the index limits, the whole sync rolls back, the previous index stays current and the error is recorded on the binding as `last_error`.

Each document's metadata records the folder, relative path, source SHA-256, extractor and character locations. Retrieval, revocation and citations work exactly as for imported documents.
