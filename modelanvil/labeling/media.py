"""Addresses a browser can load pictures, video and sound from.

An ``<img>`` or ``<video>`` can't send an API key, so the API hands out an address with a signed ticket for one item. It
works for one to two hours and stays the same within an hour, so a refreshed page keeps a playing video.
"""
from __future__ import annotations

import re
import time
from typing import BinaryIO, Iterator

from django.core import signing
from django.db.models import Q

from modelanvil.labeling.models import LabelItem

SALT = "modelanvil.labeling.media.v1"
HOUR = 3600
BLOCK = 256 * 1024


def ticket(item: LabelItem) -> str:
    return signing.Signer(salt=SALT).sign(f"{item.item_id}.{int(time.time()) // HOUR + 2}")


def item_for(value: str) -> LabelItem | None:
    try:
        item_id, hours = signing.Signer(salt=SALT).unsign(value).split(".")
        if int(hours) * HOUR < time.time():
            return None
    except (signing.BadSignature, ValueError):
        return None
    has_bytes = Q(artifact__state="committed") | Q(kind=LabelItem.Kind.SVG)
    return LabelItem.all_objects.select_related("artifact").filter(has_bytes, item_id=item_id).first()


def wanted(header: str, size: int) -> tuple[int, int] | None:
    """The first and last byte of a ``Range`` header, or nothing for the whole file. Raises ``ValueError`` outside it."""
    found = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if not found or found.groups() == ("", ""):
        return None
    first, last = found.groups()
    start = int(first) if first else max(0, size - int(last))
    end = min(int(last), size - 1) if first and last else size - 1
    if start >= size or end < start:
        raise ValueError
    return start, end


def blocks(stream: BinaryIO, start: int, length: int) -> Iterator[bytes]:
    try:
        if hasattr(stream, "seekable") and stream.seekable():
            stream.seek(start)
        else:  # an object store hands out a plain stream
            while start and (skipped := stream.read(min(BLOCK, start))):
                start -= len(skipped)
        while length and (block := stream.read(min(BLOCK, length))):
            length -= len(block)
            yield block
    finally:
        stream.close()
