"""What an answer may look like, and whether two answers say the same."""
from __future__ import annotations

import math
from typing import Any

from modelanvil.labeling.models import LabelItem, LabelRoom

MAX_MARKS = 500
MAX_TEXT = 20_000
SAME_PLACE = 0.5  # two marks are the same when they overlap at least this much (intersection over union)
MAX_SECONDS = 24 * 60 * 60


class BadAnswer(ValueError):
    """Words for the person who sent it."""


def _number(value: Any, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise BadAnswer("A mark is outside the item.")
    return round(float(value), 5)


def _box(mark: dict) -> dict:
    x, y = _number(mark.get("x"), 0, 1), _number(mark.get("y"), 0, 1)
    w, h = _number(mark.get("w"), 0, 1), _number(mark.get("h"), 0, 1)
    if not w or not h or x + w > 1.001 or y + h > 1.001:
        raise BadAnswer("A mark is outside the item.")
    return {"x": x, "y": y, "w": w, "h": h}


def _mark(room: LabelRoom, item: LabelItem, mark: Any) -> dict:
    if not isinstance(mark, dict) or mark.get("label") not in room.labels:
        raise BadAnswer("Every mark needs one of the room's labels.")
    label = {"label": mark["label"]}
    if item.kind == "text":
        start, end = mark.get("start"), mark.get("end")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(item.text):
            raise BadAnswer("A mark is outside the item.")
        return {"start": start, "end": end, **label}
    if item.kind == "image":
        return {**_box(mark), **label}
    if item.kind == "svg":
        part = mark.get("part")
        if type(part) is not int or part < 1 or f'data-part="{part}"' not in item.text:
            raise BadAnswer("That part is not in the drawing.")
        return {"part": part, **label}
    since, to = _number(mark.get("from"), 0, MAX_SECONDS), _number(mark.get("to"), 0, MAX_SECONDS)
    if to < since:
        raise BadAnswer("A mark ends before it starts.")
    place = _box(mark) if item.kind == "video" and mark.get("w") is not None else {}
    return {"from": since, "to": to, **place, **label}


def clean(room: LabelRoom, item: LabelItem, value: Any) -> dict:
    """The answer as it is stored. ``{"unsure": true}`` is always allowed: a person who can't tell should say so."""
    if not isinstance(value, dict):
        raise BadAnswer("Send an answer.")
    if value.get("unsure") is True:
        return {"unsure": True}
    if room.tool == "choose":
        labels = value.get("labels")
        if not isinstance(labels, list) or not labels or any(label not in room.labels for label in labels):
            raise BadAnswer("Choose one of the room's labels.")
        labels = [label for label in room.labels if label in labels]
        if len(labels) > 1 and not room.several:
            raise BadAnswer("Choose one label for this room.")
        return {"labels": labels}
    if room.tool == "write":
        text = value.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
            raise BadAnswer("Write an answer of at most 20,000 characters.")
        return {"text": text.strip()}
    marks = value.get("marks")
    if not isinstance(marks, list) or len(marks) > MAX_MARKS:
        raise BadAnswer("Send at most 500 marks.")
    found = []
    for mark in marks:  # nothing to mark is an answer too
        mark = _mark(room, item, mark)
        if mark not in found:
            found.append(mark)
    return {"marks": found}


def _shared(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def overlap(a: dict, b: dict) -> float:
    """How much two marks cover the same place, from 0 to 1."""
    if "part" in a:
        return float(a["part"] == b.get("part"))
    if ("w" in a) != ("w" in b):
        return 0.0
    share = 1.0
    start, end = ("start", "end") if "start" in a else ("from", "to")
    if start in a:
        both = _shared(a[start], a[end], b[start], b[end])
        whole = a[end] - a[start] + b[end] - b[start] - both
        # Two moments (marks without a length) match within half a second.
        share = both / whole if whole > 0 else float(abs(a[start] - b[start]) <= 0.5)
    if "w" in a:
        both = _shared(a["x"], a["x"] + a["w"], b["x"], b["x"] + b["w"]) * _shared(a["y"], a["y"] + a["h"], b["y"], b["y"] + b["h"])
        whole = a["w"] * a["h"] + b["w"] * b["h"] - both
        share = min(share, both / whole if whole > 0 else 0.0)
    return share


def same(a: dict, b: dict) -> bool:
    """Whether two answers say the same. Marks count as the same with the same label in about the same place."""
    if a.get("unsure") or b.get("unsure"):
        return False
    if "marks" not in a:
        if "text" in a:
            return " ".join(a["text"].split()).casefold() == " ".join(b.get("text", "").split()).casefold()
        return a == b
    left, right = a["marks"], list(b.get("marks", ()))
    if len(left) != len(right):
        return False
    for mark in left:
        fits = [other for other in right if other["label"] == mark["label"] and overlap(mark, other) >= SAME_PLACE]
        if not fits:
            return False
        right.remove(max(fits, key=lambda other: overlap(mark, other)))
    return True


def all_same(values: list[dict]) -> bool:
    return bool(values) and not values[0].get("unsure") and all(same(values[0], other) for other in values[1:])
