"""Labeling together: everyone answers the same item at the same time, then all answers are shown at once.

The round lives on the room as ``{"item", "phase", "leader", "people": {id: {"name", "seen"}}, "done", "left"}``. ``phase`` is
``answer`` while answers are hidden, and ``talk`` once they are shown. They are shown when everyone who is here answered,
or when somebody asks for it. When they are all the same the item is settled at that moment.
"""
from __future__ import annotations

from typing import Any

from django.db import transaction
from django.utils import timezone

from modelanvil.labeling import rooms
from modelanvil.labeling.models import LabelAnswer, LabelItem, LabelRoom
from modelanvil.labeling.rooms import Person, here

STEPS = ("start", "here", "leave", "show", "next", "stop")


def _pick(room: LabelRoom, after: int = 0, left: list[str] | tuple = ()) -> LabelItem | None:
    """First what the team disagrees on, then what nobody settled yet. ``left`` were passed over in this round. Checks stay personal."""
    waiting = LabelItem.all_objects.filter(room=room, check_answer__isnull=True).exclude(state__in=rooms.SETTLED).exclude(item_id__in=left)
    for rows in (waiting.filter(state=LabelItem.State.TALK), waiting):
        if found := rows.filter(number__gt=after).order_by("number").first() or rows.order_by("number").first():
            return found
    return None


def _open(live: dict[str, Any], item: LabelItem) -> None:
    # An item the team already answered apart starts with the talk: everyone has said what they think.
    live.update(item=str(item.item_id), phase="talk" if item.state == LabelItem.State.TALK else "answer")


def _show(live: dict[str, Any], item: LabelItem) -> None:
    """Show the answers. Two people who say the same settle the item, or one when nobody else is here."""
    given = list(LabelAnswer.all_objects.filter(item=item).order_by("pk"))
    if not given:
        return
    live["phase"] = "talk"
    if item.state != LabelItem.State.DECIDED:
        rooms.weigh(item, given, min(2, max(1, len(here(live)))))
        item.save(update_fields=["state", "final", "settled_by", "updated_at"])


def _look(room: LabelRoom, live: dict[str, Any]) -> None:
    item = LabelItem.all_objects.filter(room=room, item_id=live["item"]).first()
    if item is None:
        return
    if live["phase"] == "talk":  # somebody changed their answer while talking
        _show(live, item)
        return
    answered = set(LabelAnswer.all_objects.filter(item=item).values_list("person", flat=True))
    present = set(here(live))
    if present and present <= answered:
        _show(live, item)


@transaction.atomic
def after_answer(room: LabelRoom) -> None:
    room = rooms.locked(room)
    if room.together:
        _look(room, room.together)
        room.save(update_fields=["together", "updated_at"])


@transaction.atomic
def step(room: LabelRoom, person: Person, name: str, item_id: str = "") -> LabelRoom:
    """Move the round. ``item_id`` is the item the caller saw, so two people pressing "next" at once move one item, not two."""
    room = rooms.locked(room)
    live, now = room.together, timezone.now().isoformat()
    me = {"name": person.name, "seen": now}
    if name == "start":
        if live and here(live):  # somebody was quicker: join them
            live["people"][person.id] = me
        else:
            item = _pick(room)
            if item is None:
                raise ValueError("Every item in this room is settled.")
            live = {"leader": person.name, "people": {person.id: me}, "done": 0, "left": []}
            _open(live, item)
    elif not live:
        return room
    elif name == "stop":
        live = {}
    elif name == "leave":
        live["people"].pop(person.id, None)
        if here(live):
            _look(room, live)
        else:
            live = {}
    else:
        live["people"][person.id] = me
        item = LabelItem.all_objects.filter(room=room, item_id=live["item"]).first()
        if name == "here":
            _look(room, live)
        elif item_id == live["item"] and name == "show" and live["phase"] == "answer" and item:
            _show(live, item)
        elif name == "next" and item_id == live["item"]:
            if item and item.state in rooms.SETTLED:
                live["done"] += 1
            else:
                live["left"].append(item_id)
            following = _pick(room, item.number if item else 0, live["left"])
            if following is None:
                live = {}
            else:
                _open(live, following)
    room.together = live
    room.save(update_fields=["together", "updated_at"])
    return room


def view(room: LabelRoom) -> dict[str, Any] | None:
    """What every screen shows: the item, the phase and who is here, with who answered but not what."""
    live = room.together
    if not live or not (present := here(live)):
        return None
    answered = set(LabelAnswer.all_objects.filter(item__item_id=live["item"], item__room=room).values_list("person", flat=True))
    return {"item": live["item"], "phase": live["phase"], "leader": live["leader"], "done": live["done"],
            "people": [{"id": key, "name": one["name"], "answered": key in answered} for key, one in sorted(present.items(), key=lambda pair: pair[1]["name"])]}
