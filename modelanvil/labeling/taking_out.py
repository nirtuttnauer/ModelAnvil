"""Settled labels as files other tools read, and as examples a model can be trained on."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import mimetypes
from typing import Any, Iterator

from django.db import transaction

from modelanvil.artifacts.models import Artifact, Dataset, DatasetRevision
from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
from modelanvil.core.ids import uuid7
from modelanvil.data import row_sources
from modelanvil.labeling import rooms, suggesting
from modelanvil.labeling.models import LabelItem, LabelRoom

FORMATS = {"jsonl": "application/x-ndjson", "csv": "text/csv; charset=utf-8", "coco": "application/json"}
MOST_EXAMPLES = 1_000  # what one import of training examples holds
FORMULA = ("=", "+", "-", "@", "\t", "\r")


class NothingToTake(ValueError):
    """Why there is nothing to download or train on, in words for a person."""


def _file(item: LabelItem) -> str:
    """The person's own file name, or one with the item's number when the file had none."""
    if item.name:
        return item.name
    return f"item-{item.number}{(mimetypes.guess_extension(item.artifact.media_type) or '') if item.artifact else ''}"


def _row(item: LabelItem) -> dict[str, Any]:
    source = {"text": item.text} if item.kind == LabelItem.Kind.TEXT else {"file": _file(item)}
    if item.artifact:
        source["sha256"] = item.artifact.sha256
    size = {"width": item.width, "height": item.height} if item.width else {}
    return {"item": item.number, "kind": item.kind, **source, **size, **item.final, "settled": item.state}


def _jsonl(room: LabelRoom) -> str:
    return "".join(json.dumps(_row(item), ensure_ascii=False) + "\n" for item in rooms.settled(room).iterator())


def _csv(room: LabelRoom) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("item", "kind", "source", "answer", "settled"))
    for item in rooms.settled(room).iterator():
        final = item.final
        said = " | ".join(final["labels"]) if "labels" in final else final["text"] if "text" in final else json.dumps(final["marks"], ensure_ascii=False)
        cells = (item.text if item.kind == LabelItem.Kind.TEXT else _file(item), said)
        # A cell that starts like a formula would run when the file is opened in a spreadsheet.
        source, said = (f"'{cell}" if cell.startswith(FORMULA) else cell for cell in cells)
        writer.writerow((item.number, item.kind, source, said, item.state))
    return "\ufeff" + out.getvalue()


def _coco(room: LabelRoom) -> str:
    """The common format for boxes on images. Boxes are in pixels, so only images whose size is known are in it."""
    images: list[dict[str, Any]] = []
    boxes: list[dict[str, Any]] = []
    names = {label: number for number, label in enumerate(room.labels, 1)}
    for item in rooms.settled(room).filter(kind=LabelItem.Kind.IMAGE, width__isnull=False).iterator():
        images.append({"id": item.number, "file_name": _file(item), "width": item.width, "height": item.height})
        for mark in item.final["marks"]:
            x, y = round(mark["x"] * item.width, 2), round(mark["y"] * item.height, 2)
            w, h = round(mark["w"] * item.width, 2), round(mark["h"] * item.height, 2)
            boxes.append({"id": len(boxes) + 1, "image_id": item.number, "category_id": names[mark["label"]], "bbox": [x, y, w, h], "area": round(w * h, 2), "iscrowd": 0})
    if not images:
        raise NothingToTake("There are no settled images in this room yet.")
    return json.dumps({"images": images, "annotations": boxes, "categories": [{"id": number, "name": label} for label, number in names.items()]}, ensure_ascii=False)


def written(room: LabelRoom, kind: str) -> str:
    if not rooms.settled(room).exists():
        raise NothingToTake("Nothing in this room is settled yet.")
    if kind == "coco" and room.tool != LabelRoom.Tool.MARK:
        raise NothingToTake("This format holds marks on images. Use JSONL or CSV for this room.")
    return {"jsonl": _jsonl, "csv": _csv, "coco": _coco}[kind](room)


def trainable(room: LabelRoom) -> str:
    """Empty when the settled items can become training examples, else why not. Models built here learn from text."""
    if room.tool == LabelRoom.Tool.MARK or room.several:
        return "answers"
    if not rooms.settled(room).filter(kind=LabelItem.Kind.TEXT).exists():
        return "kinds" if LabelItem.all_objects.filter(room=room, check_answer__isnull=True).exclude(kind=LabelItem.Kind.TEXT).exists() else "none"
    return ""


def _examples(room: LabelRoom) -> Iterator[dict[str, Any]]:
    led = suggesting.led_items(room)
    for item in rooms.settled(room).filter(kind=LabelItem.Kind.TEXT).iterator():
        yield {"prompt": item.text, "response": item.final["labels"][0] if "labels" in item.final else item.final["text"],
               "written_by": row_sources.PERSON, **({row_sources.LED: True} if item.pk in led else {})}


def _dataset(room: LabelRoom) -> Dataset:
    """One dataset per room: labeling more later adds a version to it."""
    own = Dataset.all_objects.filter(tenant_id=room.tenant_id, project_id=room.project_id, metadata__label_room=str(room.room_id)).first()
    if own is not None:
        return own
    taken = set(Dataset.all_objects.filter(tenant_id=room.tenant_id, name__startswith=room.name).values_list("name", flat=True))
    name, number = room.name, 2
    while name in taken:
        name, number = f"{room.name} ({number})", number + 1
    return Dataset.all_objects.create(tenant_id=room.tenant_id, project_id=room.project_id, name=name, metadata={"label_room": str(room.room_id)})


@transaction.atomic
def as_examples(room: LabelRoom) -> tuple[DatasetRevision, int]:
    """Save the settled text items as a dataset, and say how many did not fit."""
    from modelanvil.data.publication import DatasetPreparationError, publish_prepared_dataset

    if trainable(room):
        raise NothingToTake("Models built here learn from text with one answer. Download these labels to use them in another tool.")
    rows = list(_examples(room))
    payload = b"".join(json.dumps(row, ensure_ascii=False).encode() + b"\n" for row in rows[:MOST_EXAMPLES])
    artifact = Artifact.all_objects.create(
        tenant_id=room.tenant_id, project_id=room.project_id, storage_location_id="local",
        object_key=f"labeling-examples/{uuid7()}.jsonl", sha256=hashlib.sha256(payload).hexdigest(), byte_size=len(payload),
        media_type="application/x-ndjson", metadata={"kind": "labeled_examples"})
    upload_staged_artifact(artifact, io.BytesIO(payload), backend=artifact_storage_backend())
    dataset = _dataset(room)
    try:
        with row_sources.declared():  # people of this team answered these, and the rows say who saw a suggestion first
            revision = publish_prepared_dataset(dataset, artifact, source_format="training", validation_percent=0, test_percent=0)
    except DatasetPreparationError as exc:
        raise NothingToTake(str(exc)) from None
    return revision, max(0, len(rows) - MOST_EXAMPLES)
