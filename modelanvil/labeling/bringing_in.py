"""Bring files into a room: text files become one item per row, every other file becomes one item."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass, field
from typing import Any, BinaryIO

from django.db import transaction
from django.db.models import Max

from modelanvil.artifacts.models import Artifact
from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
from modelanvil.core.ids import uuid7
from modelanvil.labeling import svg
from modelanvil.labeling.models import LabelItem, LabelRoom

MAX_ITEMS = 5_000
MAX_TEXT = 20_000
MB = 1024 * 1024
MAX_BYTES = {"text": 16 * MB, "svg": 5 * MB, "image": 25 * MB, "audio": 100 * MB, "video": 500 * MB}
TEXT_COLUMNS = ("text", "message", "prompt", "input", "question", "content", "body", "טקסט", "הודעה", "שאלה", "תוכן", "texto", "mensaje", "nachricht")


class NotBroughtIn(ValueError):
    """Why a file was left out, in words for the person who chose it."""


@dataclass
class Result:
    added: int = 0
    repeated: int = 0
    refused: list[dict[str, str]] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    column: str = ""


def media_type(head: bytes) -> tuple[str, str] | None:
    """The kind and media type of a file, read from its first bytes and never from its name."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image", "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image", "image/jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image", "image/gif"
    if head.startswith(b"BM") and head[6:10] == b"\0\0\0\0":
        return "image", "image/bmp"
    if head.startswith(b"RIFF"):
        return {b"WEBP": ("image", "image/webp"), b"WAVE": ("audio", "audio/wav")}.get(head[8:12])
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"avif", b"avis"):
            return "image", "image/avif"
        return ("audio", "audio/mp4") if brand in (b"M4A ", b"M4B ") else ("video", "video/mp4")
    if head.startswith(b"\x1aE\xdf\xa3"):
        return "video", "video/webm"
    if head.startswith(b"OggS"):
        return ("video", "video/ogg") if b"theora" in head else ("audio", "audio/ogg")
    if head.startswith(b"fLaC"):
        return "audio", "audio/flac"
    if head.startswith(b"ID3") or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE6 in (0xE2, 0xE4, 0xE6)):
        return "audio", "audio/mpeg"
    return None


def _table(rows: list[dict[str, Any]], wanted: str, result: Result) -> list[str]:
    columns = list(dict.fromkeys(key for row in rows[:200] for key in row if isinstance(key, str)))
    result.columns = columns
    if wanted and wanted not in columns:
        raise NotBroughtIn("There is no column with that name.")
    by_name = {column.strip().lower(): column for column in columns}
    chosen = wanted or next((by_name[name] for name in TEXT_COLUMNS if name in by_name), "")
    if not chosen and columns:  # nothing is called "text": the column with the most words in it
        chosen = max(columns, key=lambda column: sum(len(str(row.get(column) or "")) for row in rows[:200]))
    result.column = chosen
    return [str(row.get(chosen) or "") for row in rows]


def texts(raw: bytes, name: str, column: str, result: Result) -> list[str]:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise NotBroughtIn("This kind of file can't be labeled here. Use text, images, SVG, video or audio.") from None
    if "\0" in text:
        raise NotBroughtIn("This kind of file can't be labeled here. Use text, images, SVG, video or audio.")
    ending = name.lower().rsplit(".", 1)[-1]
    try:
        if ending in ("json", "jsonl", "ndjson"):
            rows = json.loads(text) if ending == "json" else [json.loads(line) for line in text.splitlines() if line.strip()]
            if not isinstance(rows, list):
                raise ValueError
            if rows and all(isinstance(row, dict) for row in rows):
                return _table(rows, column, result)
            if not all(isinstance(row, str) for row in rows):
                raise ValueError
            return rows
        if ending in ("csv", "tsv"):
            return _table(list(csv.DictReader(io.StringIO(text, newline=""), delimiter="\t" if ending == "tsv" else ",")), column, result)
    except NotBroughtIn:
        raise
    except (ValueError, csv.Error, RecursionError):
        raise NotBroughtIn("This file is damaged and can't be read.") from None
    if ending == "md":
        return [text]
    return text.splitlines()


def _add(room: LabelRoom, drafts: list[dict[str, Any]], result: Result) -> list[LabelItem]:
    """Save drafts as items. The room is locked, so numbers stay in order when two people add files at once."""
    LabelRoom.all_objects.select_for_update().get(pk=room.pk)
    here = LabelItem.all_objects.filter(room=room)
    seen = set(here.values_list("digest", flat=True))
    number = here.aggregate(last=Max("number"))["last"] or 0
    fresh = []
    for draft in drafts:
        if draft["digest"] in seen:
            result.repeated += 1
            continue
        if len(seen) >= MAX_ITEMS:
            raise NotBroughtIn("A room holds at most 5,000 items. Open another room for the rest.")
        seen.add(draft["digest"])
        number += 1
        fresh.append(LabelItem(tenant_id=room.tenant_id, room=room, number=number, **draft))
    LabelItem.all_objects.bulk_create(fresh, batch_size=500)
    result.added += len(fresh)
    return fresh


def add_texts(room: LabelRoom, values: list[str], result: Result, name: str = "") -> list[LabelItem]:
    drafts = []
    for value in values:
        value = value.replace("\0", "").strip()
        if not value:
            continue
        if len(value) > MAX_TEXT:
            raise NotBroughtIn("One of the texts is longer than 20,000 characters. Split it first.")
        drafts.append({"kind": "text", "text": value, "name": name[:255], "digest": hashlib.sha256(value.encode()).hexdigest()})
    if not drafts:
        raise NotBroughtIn("There is no text in this file.")
    with transaction.atomic():
        return _add(room, drafts, result)


def _digest(stream: BinaryIO) -> tuple[str, int]:
    digest, size = hashlib.sha256(), 0
    stream.seek(0)
    while block := stream.read(MB):
        digest.update(block)
        size += len(block)
    stream.seek(0)
    return digest.hexdigest(), size


def _add_file(room: LabelRoom, stream: BinaryIO, name: str, kind: str, media: str, result: Result) -> None:
    digest, size = _digest(stream)
    if size > MAX_BYTES[kind]:
        raise NotBroughtIn(f"This file is larger than {MAX_BYTES[kind] // MB} MB.")
    if LabelItem.all_objects.filter(room=room, digest=digest).exists():
        result.repeated += 1
        return
    artifact = Artifact.all_objects.create(
        tenant_id=room.tenant_id, project_id=room.project_id, storage_location_id="local",
        object_key=f"labeling/{room.room_id}/{uuid7()}", sha256=digest, byte_size=size, media_type=media,
        metadata={"kind": "label_item"})
    upload_staged_artifact(artifact, stream, backend=artifact_storage_backend())
    with transaction.atomic():
        fresh = _add(room, [{"kind": kind, "name": name[:255], "digest": digest, "artifact": artifact}], result)
    if not fresh:  # a teammate added the same file a moment earlier
        drop_files([artifact])


def add_file(room: LabelRoom, stream: BinaryIO, name: str, size: int, column: str, result: Result) -> None:
    """Bring in one uploaded file. Raises ``NotBroughtIn`` with the reason when it can't."""
    stream.seek(0)
    head = stream.read(4096)
    stream.seek(0)
    if not head:
        raise NotBroughtIn("This file is empty.")
    if found := media_type(head):
        _add_file(room, stream, name, *found, result)
        return
    if name.lower().endswith(".svg") or b"<svg" in head[:4096]:
        if size > MAX_BYTES["svg"]:
            raise NotBroughtIn("This drawing is larger than 5 MB.")
        try:
            drawing, _ = svg.clean(stream.read())
        except svg.SvgRefused as exc:
            raise NotBroughtIn(str(exc)) from None
        with transaction.atomic():
            _add(room, [{"kind": "svg", "name": name[:255], "text": drawing, "digest": hashlib.sha256(drawing.encode()).hexdigest()}], result)
        return
    if size > MAX_BYTES["text"]:
        raise NotBroughtIn("This text file is larger than 16 MB.")
    add_texts(room, texts(stream.read(), name, column, result), result, name)


def drop_files(artifacts: list[Artifact]) -> None:
    """Delete stored files that no item uses any more."""
    from modelanvil.artifacts import removal
    from modelanvil.ops import deletion

    for artifact in artifacts:
        deletion.carry_out(removal.FILE, artifact.artifact_id, artifact.project, tenant=artifact.tenant_id)
