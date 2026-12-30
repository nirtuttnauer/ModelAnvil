"""Working in a room: who gets which item, what an answer changes, and what the team's answers add up to."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import combinations
from typing import Any, Iterable

from django.db import transaction
from django.db.models import Count, F, OuterRef, Q, QuerySet, Subquery
from django.db.models.functions import Coalesce
from django.utils import timezone

from modelanvil.labeling import answers
from modelanvil.labeling.models import LabelAnswer, LabelComment, LabelGlimpse, LabelItem, LabelRoom, LabelTurn

TURN = timedelta(minutes=5)  # how long an open item stays yours without an answer
AWAY = timedelta(seconds=25)  # a screen in a round together says it is still here every few seconds
SETTLED = (LabelItem.State.AGREED, LabelItem.State.DECIDED)


@dataclass(frozen=True)
class Person:
    id: str
    name: str


def locked(room: LabelRoom) -> LabelRoom:
    """The room, held until the transaction ends. Everything that hands out or settles items goes through it."""
    return LabelRoom.all_objects.select_for_update().get(pk=room.pk)


def here(live: dict[str, Any]) -> dict[str, dict[str, str]]:
    """The people whose screens are in the round right now."""
    since = timezone.now() - AWAY
    return {key: one for key, one in live.get("people", {}).items() if datetime.fromisoformat(one["seen"]) >= since}


def round_on(room: LabelRoom, item: LabelItem) -> dict[str, Any] | None:
    """The round together, when it is on this item now."""
    live = room.together
    return live if live.get("item") == str(item.item_id) and here(live) else None


def _count(model: type, **where: Any) -> Any:
    rows = model.all_objects.filter(item=OuterRef("pk"), **where).order_by().values("item").annotate(n=Count("pk")).values("n")
    return Coalesce(Subquery(rows), 0)


@transaction.atomic
def next_item(room: LabelRoom, person: Person, after: int = 0, skipped: Iterable[int] = ()) -> LabelItem | None:
    """The next item that still needs this person's answer, reserved for them so a teammate gets another one.

    Unanswered checks come first, and each person sees a check once. With a model's suggestions, the ones it was not sure
    of come first, except those this person ``skipped``."""
    room, now, skipped = locked(room), timezone.now(), list(skipped)
    LabelTurn.all_objects.filter(item__room=room).filter(Q(until__lte=now) | Q(person=person.id)).delete()
    open_items = (LabelItem.all_objects.filter(room=room, state=LabelItem.State.OPEN)
                  .exclude(answers__person=person.id)
                  .exclude(item_id__in=[room.together["item"]] if here(room.together) else []))
    checks = (open_items.filter(check_answer__isnull=False).exclude(number__in=skipped)
              .filter(number__gt=after).order_by("number"))
    waiting = (open_items.filter(check_answer__isnull=True)
               .annotate(given=_count(LabelAnswer), taken=_count(LabelTurn))
               .filter(given__lt=room.answers_needed - F("taken")).order_by("number"))
    doubtful = waiting.filter(doubt=2).exclude(number__in=skipped).first() if room.helper else None
    item = checks.first() or doubtful or waiting.filter(number__gt=after).first() or waiting.first()
    if item is not None:
        LabelTurn.all_objects.create(tenant_id=room.tenant_id, item=item, person=person.id, until=now + TURN)
    return item


def weigh(item: LabelItem, given: list[LabelAnswer], needed: int) -> None:
    """Settle the item, or say that its answers differ, from the answers it has. A check stays open."""
    if item.check_answer is not None:
        item.state, item.final, item.settled_by = LabelItem.State.OPEN, None, ""
        return
    values = [answer.value for answer in given]
    if len(values) < needed or not values:
        item.state, item.final, item.settled_by = LabelItem.State.OPEN, None, ""
    elif answers.all_same(values):
        item.state, item.final, item.settled_by = LabelItem.State.AGREED, values[0], ""
    else:
        item.state, item.final, item.settled_by = LabelItem.State.TALK, None, ""


@transaction.atomic
def answer(item: LabelItem, person: Person, value: Any, size: Any = None) -> LabelItem:
    room = locked(item.room)
    item = LabelItem.all_objects.select_for_update().get(pk=item.pk)
    said = answers.clean(room, item, value)
    mine = LabelAnswer.all_objects.filter(item=item, person=person.id).first()
    others = LabelAnswer.all_objects.filter(item=item).exclude(person=person.id).exists()
    live = round_on(room, item)
    # Until the others' answers or a model's suggestion are shown, a changed answer is still a first answer.
    unseen = live["phase"] == "answer" if live else not (others or item.doubt)
    if mine is None:
        LabelAnswer.all_objects.create(tenant_id=room.tenant_id, item=item, person=person.id, person_name=person.name, value=said, first=said,
                                       led=LabelGlimpse.all_objects.filter(item=item, person=person.id).exists())
    else:
        mine.value, mine.person_name = said, person.name
        if unseen:
            mine.first = said
        mine.save(update_fields=["value", "first", "person_name", "updated_at"])
    LabelTurn.all_objects.filter(item=item, person=person.id).delete()
    if item.width is None and isinstance(size, list) and len(size) == 2 and all(type(side) is int and 0 < side <= 100_000 for side in size):
        item.width, item.height = size
    if item.check_answer is None and item.state != LabelItem.State.DECIDED and not live:
        weigh(item, list(item.answers(manager="all_objects").order_by("pk")), room.answers_needed)
    item.save(update_fields=["state", "final", "settled_by", "width", "height", "updated_at"])
    return item


@transaction.atomic
def decide(item: LabelItem, person: Person, value: Any) -> LabelItem:
    """The team talked, and this is the answer."""
    room = locked(item.room)
    item = LabelItem.all_objects.select_for_update().get(pk=item.pk)
    if item.check_answer is not None:
        raise answers.BadAnswer("A check keeps its own answer.")
    said = answers.clean(room, item, value)
    if said.get("unsure"):
        raise answers.BadAnswer("Choose the answer the team agreed on.")
    item.state, item.final, item.settled_by = LabelItem.State.DECIDED, said, person.name
    item.save(update_fields=["state", "final", "settled_by", "updated_at"])
    return item


@transaction.atomic
def undecide(item: LabelItem) -> LabelItem:
    """Take a decision back: the item is again what its answers say."""
    room = locked(item.room)
    item = LabelItem.all_objects.select_for_update().get(pk=item.pk)
    weigh(item, list(item.answers(manager="all_objects").order_by("pk")), room.answers_needed)
    item.save(update_fields=["state", "final", "settled_by", "updated_at"])
    return item


@transaction.atomic
def comment(item: LabelItem, person: Person, text: str, guide: bool) -> LabelComment:
    """Say something about an item. With ``guide`` it also becomes a rule everyone in the room sees."""
    said = LabelComment.all_objects.create(tenant_id=item.tenant_id, item=item, person=person.id, person_name=person.name, text=text)
    if guide:
        room = locked(item.room)
        room.decisions = [*room.decisions, {"text": text, "item": item.number, "by": person.name}][-100:]
        room.save(update_fields=["decisions", "updated_at"])
    return said


def may_see(room: LabelRoom, item: LabelItem, person: Person, given: list[LabelAnswer]) -> bool:
    """Teammates' answers stay hidden until you gave your own, so nobody is led by the first one."""
    if live := round_on(room, item):
        return live["phase"] == "talk"
    return item.state in SETTLED or any(one.person == person.id for one in given)


def progress(room: LabelRoom) -> dict[str, int]:
    counts = Counter(dict(LabelItem.all_objects.filter(room=room, check_answer__isnull=True).values_list("state").annotate(n=Count("pk")).order_by()))
    return {"items": sum(counts.values()), "settled": sum(counts[state] for state in SETTLED), "talk": counts[LabelItem.State.TALK],
            "checks": LabelItem.all_objects.filter(room=room, check_answer__isnull=False).count()}


def _chosen(value: dict) -> set[str]:
    return set(value.get("labels", ())) | {mark["label"] for mark in value.get("marks", ())}


def report(room: LabelRoom) -> dict[str, Any]:
    """Who did how much, how often first answers matched, which labels the team mixes up, and how checks went."""
    given: dict[int, list[LabelAnswer]] = {}
    people: dict[str, dict[str, Any]] = {}
    for one in LabelAnswer.all_objects.filter(item__room=room).select_related("item").order_by("item_id", "pk"):
        entry = people.setdefault(one.person, {"name": one.person_name, "answers": 0, "compared": 0, "matched": 0,
                                               "checks_answered": 0, "checks_correct": 0})
        entry["name"] = one.person_name
        if one.item.check_answer is not None:
            entry["checks_answered"] += 1
            entry["checks_correct"] += int(answers.same(one.value, one.item.check_answer))
            continue
        entry["answers"] += 1
        given.setdefault(one.item_id, []).append(one)
    pairs = matched = 0
    mixed: Counter[tuple[str, str]] = Counter()
    for rows in given.values():
        for a, b in combinations(rows, 2):
            fits = answers.same(a.first, b.first)
            pairs, matched = pairs + 1, matched + fits
            for one in (a, b):
                people[one.person]["compared"] += 1
                people[one.person]["matched"] += fits
            if room.tool == "choose" and not fits:
                left, right = _chosen(a.first), _chosen(b.first)
                mixed.update({tuple(sorted((x, y))) for x in left - right for y in right - left})
    labels: Counter[str] = Counter()
    for final in LabelItem.all_objects.filter(room=room, state__in=SETTLED, check_answer__isnull=True).values_list("final", flat=True):
        labels.update(_chosen(final))
    checks_total = LabelItem.all_objects.filter(room=room, check_answer__isnull=False).count()
    checks_answered = sum(entry["checks_answered"] for entry in people.values())
    checks_correct = sum(entry["checks_correct"] for entry in people.values())
    return {"people": sorted(people.values(), key=lambda entry: -entry["answers"]), "compared": pairs, "matched": matched,
            "mixed_up": [{"labels": list(names), "times": times} for names, times in mixed.most_common(5)],
            "labels": [{"label": label, "items": labels[label]} for label in room.labels],
            "checks": {"total": checks_total, "answered": checks_answered, "correct": checks_correct}}


def settled(room: LabelRoom) -> QuerySet[LabelItem]:
    return LabelItem.all_objects.filter(room=room, state__in=SETTLED, check_answer__isnull=True).select_related("artifact").order_by("number")
