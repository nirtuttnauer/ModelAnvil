"""Labeling rooms API: a team labels text, images, SVG drawings, video and audio together."""
from __future__ import annotations

import hashlib
import re
from typing import Any

from django.db import transaction
from django.db.models import Count
from django.http import HttpResponse, StreamingHttpResponse
from rest_framework import serializers
from rest_framework.decorators import action
from rest_framework.exceptions import NotFound, ValidationError
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.api.views.registries import TenantScopedViewSet
from modelanvil.artifacts.models import Artifact
from modelanvil.artifacts.storage import artifact_storage_backend
from modelanvil.core.exceptions import WorkflowConflict
from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_project, get_active_tenant, set_active_project, set_active_tenant
from modelanvil.identity.models import ApiKey, Role, get_accessible_queryset
from modelanvil.labeling import answers, bringing_in, media, rooms, suggesting, taking_out, together
from modelanvil.labeling.models import LabelAnswer, LabelItem, LabelRoom
from modelanvil.live.identity import person_for

PAGE = 60
UUID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
SHOWN = {"all": {}, "open": {"state": "open"}, "talk": {"state": "talk"}, "settled": {"state__in": rooms.SETTLED}}


def person(request: Request) -> rooms.Person:
    """The same id and name teammates see on the live channel."""
    if not isinstance(request.user, ApiKey):
        raise ValidationError("Sign in to label.")
    found = person_for(request.user, getattr(request, "modelanvil_role", ""), get_active_project())
    return rooms.Person(found.user_id, found.name)


class RoomSerializer(serializers.ModelSerializer):
    labels = serializers.ListField(child=serializers.CharField(max_length=60), max_length=60, required=False)
    guide = serializers.CharField(max_length=20_000, allow_blank=True, required=False)
    answers_needed = serializers.IntegerField(min_value=1, max_value=9, required=False)
    progress = serializers.SerializerMethodField()
    together = serializers.SerializerMethodField()
    helper = serializers.SerializerMethodField(help_text="The name of the model that suggests answers, or empty.")
    trainable = serializers.SerializerMethodField(help_text="Empty when the settled labels can train a model here, else why not: answers, kinds or none.")

    def get_progress(self, room: LabelRoom) -> dict[str, int]:
        return rooms.progress(room)

    def get_together(self, room: LabelRoom) -> dict[str, Any] | None:
        return together.view(room)

    def get_helper(self, room: LabelRoom) -> str:
        return room.helper.get("name", "")

    def get_trainable(self, room: LabelRoom) -> str:
        return taking_out.trainable(room)

    def validate(self, data: dict[str, Any]) -> dict[str, Any]:
        room = self.instance
        if room and "tool" in data and data["tool"] != room.tool:
            raise ValidationError({"tool": "A room keeps its kind of question. Open another room instead."})
        tool = data.get("tool", room.tool if room else LabelRoom.Tool.CHOOSE)
        labels = list(dict.fromkeys(label.strip() for label in data.get("labels", room.labels if room else []) if label.strip()))
        if tool == LabelRoom.Tool.WRITE:
            labels = []
        elif len(labels) < (2 if tool == LabelRoom.Tool.CHOOSE else 1):
            raise ValidationError({"labels": "Add at least two labels." if tool == LabelRoom.Tool.CHOOSE else "Add at least one label."})
        if room and set(room.labels) - set(labels) and LabelAnswer.all_objects.filter(item__room=room).exists():
            raise ValidationError({"labels": "Labels that may have been used already can't be removed. You can add new ones."})
        return {**data, "labels": labels}

    class Meta:
        model = LabelRoom
        fields = ["room_id", "name", "question", "tool", "labels", "several", "guide", "decisions", "answers_needed", "together", "progress",
                  "trainable", "helper", "created_by", "created_at"]
        read_only_fields = ["room_id", "decisions", "created_by", "created_at"]


def brief(item: LabelItem) -> dict[str, Any]:
    return {"item_id": item.item_id, "number": item.number, "kind": item.kind, "name": item.name, "state": item.state,
            "text": item.text[:140] if item.kind == LabelItem.Kind.TEXT else "",
            "media": _address(item) if item.kind not in (LabelItem.Kind.TEXT, LabelItem.Kind.AUDIO) else None, "people": getattr(item, "given", None),
            "is_check": item.check_answer is not None}


def _address(item: LabelItem) -> str | None:
    return f"/api/v1/labeling-media/{media.ticket(item)}/" if item.artifact_id or item.kind == LabelItem.Kind.SVG else None


def shown(item: LabelItem, me: rooms.Person, role: str = "") -> dict[str, Any]:
    given = list(item.answers(manager="all_objects").order_by("pk"))
    open_answers = rooms.may_see(item.room, item, me, given)
    mine = next((one for one in given if one.person == me.id), None)
    suggested = suggesting.visible(item.room, item, mine is not None)
    if suggested and mine is None and role != Role.VIEWER:
        suggesting.glimpsed([item], me)
    result = None
    if item.check_answer is not None and mine is not None:
        result = {"correct": answers.same(mine.value, item.check_answer), "expected": item.check_answer}
    return {
        "item_id": item.item_id, "room_id": item.room.room_id, "number": item.number, "kind": item.kind, "name": item.name, "text": item.text,
        "media": _address(item), "state": item.state, "final": item.final if open_answers else None, "settled_by": item.settled_by,
        "mine": mine.value if mine else None, "is_check": item.check_answer is not None, "check_result": result,
        "suggestion": {"value": item.suggestion["value"], "sure": item.doubt == suggesting.SURE, "by": item.suggestion["by"]} if suggested else None,
        # Always who answered; what they answered only once you gave your own.
        "answers": [{"person": one.person, "name": one.person_name, "value": one.value if open_answers else None} for one in given],
        "comments": [{"comment_id": one.comment_id, "person": one.person, "name": one.person_name, "text": one.text, "created_at": one.created_at}
                     for one in item.comments(manager="all_objects").order_by("pk")] if open_answers else [],
    }


MAX_CHECKS = 50


def cleaned_checks(room: LabelRoom, raw: Any) -> list[tuple[str, dict[str, Any]]]:
    """Validate check items and their expected answers for a room, in the words a person reads when one is refused."""
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_CHECKS:
        raise ValidationError({"checks": f"Send 1 to {MAX_CHECKS} checks."})
    found = []
    for check in raw:
        if not isinstance(check, dict) or set(check) - {"text", "value", "kind"} or check.get("kind", "text") != "text":
            raise ValidationError({"checks": "Each check needs text and an expected answer, for a text item."})
        text = check.get("text")
        if not isinstance(text, str):
            raise ValidationError({"checks": "Each check needs text."})
        text = text.replace("\0", "").strip()
        if not text:
            raise ValidationError({"checks": "Each check needs text."})
        if len(text) > bringing_in.MAX_TEXT:
            raise ValidationError({"checks": "One of the texts is longer than 20,000 characters. Split it first."})
        try:
            value = answers.clean(room, LabelItem(room=room, kind=LabelItem.Kind.TEXT, text=text), check.get("value"))
        except answers.BadAnswer as exc:
            raise ValidationError({"checks": str(exc)}) from None
        if value.get("unsure"):
            raise ValidationError({"checks": "A check needs a known answer, not \"can't tell\"."})
        found.append((text, value))
    return found


def asking(request: Request, room: LabelRoom) -> suggesting.Ask:
    """Ask the room's model through the app's own chat, as this person: their role, the project's limits and its privacy rules apply."""
    from modelanvil.agent_access.dispatch import Dispatcher
    from modelanvil.agent_access.tools import Context, ToolError, _chat
    from modelanvil.builds import asking as build_asking, teachers
    from modelanvil.runners.external_inference import only_target

    helper, tenant, project = room.helper, get_active_tenant(), get_active_project()
    if not helper:
        raise WorkflowConflict("Choose a model for suggestions first.")
    far = helper["where"] == teachers.OUTSIDE
    if far:
        now = next((one for one in teachers.outside(tenant, project) if one["id"] == helper["model"]), None)
        if now is None or any(now[key] != helper[key] for key in teachers.CONNECTION):
            raise WorkflowConflict(f"{helper['name']} is not allowed in this project any more, or goes to another address. Nothing was sent. Choose a model again.")
    target = tuple(helper[key] for key in teachers.CONNECTION) if far else None
    signed_in = {name: value for name in ("Cookie", "X-Workspace") if (value := request.headers.get(name))}

    class AsPerson(Dispatcher):
        def call(self, method: str, path: str, **kwargs: Any) -> Any:
            try:
                return super().call(method, path, headers=signed_in, **kwargs)
            finally:  # the inner request leaves its own workspace behind
                set_active_tenant(tenant)
                set_active_project(project)

    ctx = Context(AsPerson(request, authorization=request.headers.get("Authorization"), project_id=project), str(project) if project else None)
    place: dict[str, Any] = {}

    def ask(messages: list[dict[str, str]], max_tokens: int) -> str:
        try:
            with only_target(target):
                if "device" not in place:
                    place["device"] = None if far else build_asking.gpu_for(ctx, helper["model"])
                try:
                    reply = _chat(ctx, helper["model"], messages, max_tokens, 0, device=place["device"])
                except ToolError as exc:
                    if not place["device"] or build_asking.is_busy(exc) or not build_asking.GPU_REFUSED.search(f"{exc.message} {exc.details or ''}"):
                        raise
                    place["device"] = None  # the graphics card can't run it, the processor can
                    reply = _chat(ctx, helper["model"], messages, max_tokens, 0)
                return reply["reply"] or ""
        except ToolError as exc:
            if build_asking.is_busy(exc):
                raise Busy from None
            if re.search(r"context|too long|too many tokens", f"{exc.message} {exc.details or ''}", re.IGNORECASE):
                raise suggesting.TooLong from None
            raise WorkflowConflict(exc.message) from None
    return ask


class Busy(Exception):
    """The computer runs another model right now. Asking again later works."""


class RoomViewSet(TenantScopedViewSet):
    """Labeling rooms: one question, many items, and the whole team answering."""
    queryset = LabelRoom.objects.all()
    serializer_class = RoomSerializer
    lookup_field = "room_id"
    http_method_names = ["get", "post", "patch", "delete", "head", "options"]
    parser_classes = (JSONParser, MultiPartParser, FormParser)
    # Labeling is the reviewer's work. Opening, changing and deleting rooms, and adding files, needs an engineer.
    action_write_roles = {"next": Role.REVIEWER, "together": Role.REVIEWER, "groups": Role.REVIEWER}

    def perform_create(self, serializer: RoomSerializer) -> None:
        serializer.save(tenant_id=get_active_tenant(), project_id=get_active_project(), created_by=person(self.request).name)
        record_audit("labeling.open", "label_room", serializer.instance.room_id, input_snapshot={"tool": serializer.instance.tool})

    def perform_destroy(self, room: LabelRoom) -> None:
        room_id = room.room_id
        with transaction.atomic():
            files = list(Artifact.all_objects.filter(label_items__room=room).select_related("project"))
            count = room.items(manager="all_objects").count()
            room.delete()
        bringing_in.drop_files(files)
        record_audit("labeling.delete", "label_room", room_id, input_snapshot={"items": count})

    @action(detail=True, methods=["get", "post"])
    def items(self, request: Request, room_id: str | None = None) -> Response:
        """List items (``show``: all, open, talk or settled; ``page``; ``number`` for one), or add some: ``files`` or ``texts``."""
        room = self.get_object()
        if request.method == "GET":
            where = SHOWN.get(request.query_params.get("show", "all"))
            page = request.query_params.get("page", "1")
            if where is None or not page.isdecimal() or not 0 < int(page) <= 1000:
                raise ValidationError("Show all, open, talk or settled, and a page from 1.")
            rows = LabelItem.all_objects.filter(room=room, **where)
            if (number := request.query_params.get("number", "")).isdecimal():
                rows = rows.filter(number=int(number[:9]))
            start = (int(page) - 1) * PAGE
            found = rows.annotate(given=Count("answers")).order_by("number")[start:start + PAGE]
            return Response({"count": rows.count(), "page_size": PAGE, "results": [brief(item) for item in found]})
        result = bringing_in.Result()
        column = str(request.data.get("column", ""))[:200]
        files = request.FILES.getlist("files")
        texts = request.data.get("texts") if not files else None
        if texts is not None and (not isinstance(texts, list) or not all(isinstance(text, str) for text in texts)):
            raise ValidationError({"texts": "Send a list of texts."})
        if not files and not texts:
            raise ValidationError("Choose files or paste text to label.")
        for file in files:
            try:
                bringing_in.add_file(room, file.file, file.name or "", file.size, column, result)
            except bringing_in.NotBroughtIn as exc:
                result.refused.append({"name": file.name, "why": str(exc)})
        if texts:
            try:
                bringing_in.add_texts(room, texts, result)
            except bringing_in.NotBroughtIn as exc:
                raise ValidationError({"texts": str(exc)}) from None
        record_audit("labeling.add", "label_room", room.room_id, input_snapshot={"added": result.added})
        return Response(vars(result), status=201 if result.added else 200)

    @action(detail=True, methods=["post"])
    def checks(self, request: Request, room_id: str | None = None) -> Response:
        """Add text items with a known expected answer. Each person answers a check once, and it never settles."""
        room = self.get_object()
        checks = cleaned_checks(room, request.data.get("checks"))
        result = bringing_in.Result()
        try:
            with transaction.atomic():
                fresh = bringing_in.add_texts(room, [text for text, _ in checks], result)
                expected = {}
                for text, value in checks:
                    expected.setdefault(hashlib.sha256(text.encode()).hexdigest(), value)
                for item in fresh:
                    item.check_answer = expected[item.digest]
                    item.save(update_fields=["check_answer", "updated_at"])
        except bringing_in.NotBroughtIn as exc:
            raise ValidationError({"checks": str(exc)}) from None
        record_audit("labeling.add_checks", "label_room", room.room_id, input_snapshot={"added": result.added})
        return Response(vars(result), status=201 if result.added else 200)

    @action(detail=True, methods=["post"])
    def next(self, request: Request, room_id: str | None = None) -> Response:
        """The next item for you, kept apart from what teammates have open. ``item`` is null when nothing is left for you."""
        after = request.data.get("after", 0)
        if type(after) is not int or after < 0:
            raise ValidationError({"after": "Send the number of the item you just did."})
        skipped = request.data.get("skipped", [])
        if not isinstance(skipped, list) or len(skipped) > 5_000 or not all(type(one) is int for one in skipped):
            raise ValidationError({"skipped": "Send the numbers of the items you left for later."})
        me = person(request)
        request._request.live_quiet = True
        item = rooms.next_item(self.get_object(), me, after, skipped)
        return Response({"item": shown(item, me, getattr(request, "modelanvil_role", "")) if item else None})

    @action(detail=True, methods=["post"])
    def together(self, request: Request, room_id: str | None = None) -> Response:
        """A round everyone answers at once. ``step``: start, here, leave, show, next or stop."""
        name = request.data.get("step")
        if name not in together.STEPS:
            raise ValidationError({"step": "Use start, here, leave, show, next or stop."})
        room = self.get_object()
        before = together.view(room)
        try:
            room = together.step(room, person(request), name, str(request.data.get("item", "")))
        except ValueError as exc:
            raise WorkflowConflict(str(exc)) from None
        after = together.view(room)
        # Every screen says "here" every few seconds. Teammates only hear about it when the round really changed.
        request._request.live_quiet = before == after
        return Response({"together": after, "progress": rooms.progress(room)})

    @action(detail=True, methods=["get", "post"])
    def suggest(self, request: Request, room_id: str | None = None) -> Response:
        """A model's suggestions. GET says how far they are. ``step``: start (with ``model``), work (a few seconds of it) or stop."""
        from modelanvil.builds import teachers
        room = self.get_object()
        if request.method == "GET":
            state = suggesting.state(room)
            if not state["on"]:  # who else could be asked, with what is known about each
                state["outside"] = teachers.outside(get_active_tenant(), get_active_project())
            return Response(state)
        step = request.data.get("step")
        if step == "start":
            try:
                wanted = str(request.data.get("model") or "")
                choice = teachers.choose(get_active_tenant(), get_active_project(), wanted) if wanted not in ("", teachers.THIS_COMPUTER) else None
                if choice is None:
                    raise ValidationError({"model": "Choose the model that suggests labels."})
                room = suggesting.start(room, choice)
            except suggesting.CantSuggest as exc:
                raise WorkflowConflict(str(exc)) from None
            except ValueError:
                raise ValidationError({"model": "This model can't be used in this project. Choose another one, or allow it under Privacy and data in Settings."}) from None
            record_audit("labeling.suggest", "label_room", room.room_id, input_snapshot={
                "model": choice["name"], "where": choice["where"], "provider": choice.get("provider", "")})
        elif step == "stop":
            room = suggesting.stop(room)
            record_audit("labeling.stop_suggesting", "label_room", room.room_id)
        elif step == "work":
            busy = False
            made = 0
            try:
                made = suggesting.work(room, person(request), asking(request, room))
            except Busy:
                busy = True
            request._request.live_quiet = not made
            room.refresh_from_db()
            return Response({**suggesting.state(room), "made": made, "busy": busy})
        else:
            raise ValidationError({"step": "Use start, work or stop."})
        return Response(suggesting.state(room))

    @action(detail=True, methods=["get", "post"])
    def groups(self, request: Request, room_id: str | None = None) -> Response:
        """Items the model is sure of, by label. POST ``items`` to answer those with the suggestion, as yourself."""
        room, me = self.get_object(), person(request)
        if request.method == "POST":
            wanted = request.data.get("items")
            if not isinstance(wanted, list) or not 0 < len(wanted) <= suggesting.GROUP or not all(isinstance(one, str) and UUID.fullmatch(one) for one in wanted):
                raise ValidationError({"items": f"Send up to {suggesting.GROUP} items."})
            return Response({"accepted": suggesting.accept(room, me, wanted), "progress": rooms.progress(room)})
        found = suggesting.groups(room, me)
        if getattr(request, "modelanvil_role", "") != Role.VIEWER:
            suggesting.glimpsed(LabelItem.all_objects.filter(item_id__in=[one["item_id"] for group in found for one in group["items"]]), me)
        return Response({"groups": found})

    @action(detail=True, methods=["post"])
    def rule(self, request: Request, room_id: str | None = None) -> Response:
        """Ask the model for a rule that tells ``suggested`` from ``answer``, from items where it was wrong. Nothing is saved."""
        room = self.get_object()
        suggested, meant = request.data.get("suggested"), request.data.get("answer")
        if suggested not in room.labels or meant not in room.labels:
            raise ValidationError({"suggested": "Name two labels of this room."})
        request._request.live_quiet = True
        try:
            return Response({"text": suggesting.propose_rule(room, suggested, meant, asking(request, room))})
        except suggesting.CantSuggest as exc:
            raise WorkflowConflict(str(exc)) from None
        except Busy:
            raise WorkflowConflict("The computer is busy with another model. Try again when it is done.") from None

    @action(detail=True, methods=["get"])
    def report(self, request: Request, room_id: str | None = None) -> Response:
        """Who labeled how much, how often first answers matched, and which labels get mixed up."""
        room = self.get_object()
        return Response({**rooms.report(room), "model": suggesting.report(room)})

    @action(detail=True, methods=["get"])
    def export(self, request: Request, room_id: str | None = None) -> HttpResponse:
        """Settled labels as a file. ``as``: jsonl, csv or coco (boxes on images)."""
        kind = request.query_params.get("as", "jsonl")
        if kind not in taking_out.FORMATS:
            raise ValidationError({"as": "Use jsonl, csv or coco."})
        try:
            text = taking_out.written(self.get_object(), kind)
        except taking_out.NothingToTake as exc:
            raise WorkflowConflict(str(exc)) from None
        response = HttpResponse(text, content_type=taking_out.FORMATS[kind])
        response["Content-Disposition"] = f'attachment; filename="labels.{"json" if kind == "coco" else kind}"'
        return response

    @action(detail=True, methods=["post"])
    def examples(self, request: Request, room_id: str | None = None) -> Response:
        """Save the settled labels as examples a model can learn from."""
        room = self.get_object()
        try:
            revision, left_out = taking_out.as_examples(room)
        except taking_out.NothingToTake as exc:
            raise WorkflowConflict(str(exc)) from None
        record_audit("labeling.examples", "label_room", room.room_id, input_snapshot={"rows": revision.row_count})
        return Response({"dataset_id": revision.dataset.dataset_id, "revision_id": revision.revision_id, "name": revision.dataset.name,
                         "rows": revision.row_count, "left_out": left_out}, status=201)


class ItemViewSet(TenantScopedViewSet):
    """One item in a labeling room, with everybody's answers once you gave yours."""
    queryset = LabelItem.objects.select_related("room", "artifact")
    lookup_field = "item_id"
    http_method_names = ["get", "post", "delete", "head", "options"]
    action_write_roles = {"answer": Role.REVIEWER, "decide": Role.REVIEWER, "undecide": Role.REVIEWER, "comments": Role.REVIEWER}
    serializer_class = RoomSerializer

    def get_queryset(self):  # type: ignore[no-untyped-def]
        return super().get_queryset().filter(room__in=get_accessible_queryset(LabelRoom))

    def list(self, request: Request, *args: Any, **kwargs: Any) -> Response:
        raise NotFound("List items through their room.")

    def create(self, request: Request, *args: Any, **kwargs: Any) -> Response:
        raise NotFound("Add items through their room.")

    def _shown(self, item: LabelItem) -> Response:
        fresh = LabelItem.all_objects.select_related("room", "artifact").get(pk=item.pk)
        return Response(shown(fresh, person(self.request), getattr(self.request, "modelanvil_role", "")))

    def retrieve(self, request: Request, *args: Any, **kwargs: Any) -> Response:
        return self._shown(self.get_object())

    def perform_destroy(self, item: LabelItem) -> None:
        file = item.artifact
        room_id = item.room.room_id
        item.delete()
        if file:
            bringing_in.drop_files([file])
        record_audit("labeling.remove_item", "label_room", room_id)

    @action(detail=True, methods=["post"])
    def answer(self, request: Request, item_id: str | None = None) -> Response:
        """Your answer: ``value`` with ``labels``, ``marks``, ``text`` or ``unsure``. Sending again changes it."""
        item = self.get_object()
        try:
            rooms.answer(item, person(request), request.data.get("value"), request.data.get("size"))
        except answers.BadAnswer as exc:
            raise ValidationError({"value": str(exc)}) from None
        together.after_answer(item.room)
        return self._shown(item)

    @action(detail=True, methods=["post"])
    def decide(self, request: Request, item_id: str | None = None) -> Response:
        """The answer the team agreed on after talking."""
        item, me = self.get_object(), person(request)
        if not rooms.may_see(item.room, item, me, list(item.answers(manager="all_objects").all())):
            raise WorkflowConflict("Give your own answer first, then decide together.")
        try:
            rooms.decide(item, me, request.data.get("value"))
        except answers.BadAnswer as exc:
            raise ValidationError({"value": str(exc)}) from None
        return self._shown(item)

    @action(detail=True, methods=["post"])
    def undecide(self, request: Request, item_id: str | None = None) -> Response:
        """Take a decision back."""
        item = self.get_object()
        rooms.undecide(item)
        return self._shown(item)

    @action(detail=True, methods=["post"])
    def comments(self, request: Request, item_id: str | None = None) -> Response:
        """Say something about this item. ``guide``: true also adds it to the room's rules."""
        text = request.data.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            raise ValidationError({"text": "Write a comment of at most 2,000 characters."})
        item = self.get_object()
        rooms.comment(item, person(request), text.strip(), request.data.get("guide") is True)
        return self._shown(item)


class LabelMedia(APIView):
    """The bytes of a picture, video or sound, for a browser element that can't send a key. The address carries a signed ticket."""
    authentication_classes = ()
    permission_classes = ()

    def get(self, request: Request, ticket: str) -> HttpResponse | StreamingHttpResponse:
        item = media.item_for(ticket)
        if item is None:
            raise NotFound()
        if item.kind == LabelItem.Kind.SVG:  # kept as the cleaned text, never as the file that was uploaded
            response = HttpResponse(item.text, content_type="image/svg+xml; charset=utf-8")
            response["Cache-Control"] = "private, max-age=3600"
            response["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; sandbox"
            response["X-Content-Type-Options"] = "nosniff"
            return response
        file = item.artifact
        size = file.byte_size
        try:
            part = media.wanted(request.headers.get("Range", ""), size)
        except ValueError:
            response = HttpResponse(status=416)
            response["Content-Range"] = f"bytes */{size}"
            return response
        start, end = part or (0, size - 1)
        stream = artifact_storage_backend().open(file.tenant_id, str(file.object_key))
        response = StreamingHttpResponse(media.blocks(stream, start, end - start + 1), status=206 if part else 200, content_type=file.media_type)
        response["Content-Length"] = str(end - start + 1)
        if part:
            response["Content-Range"] = f"bytes {start}-{end}/{size}"
        response["Accept-Ranges"] = "bytes"
        response["Cache-Control"] = "private, max-age=3600"
        response["Content-Security-Policy"] = "default-src 'none'; sandbox"
        response["X-Content-Type-Options"] = "nosniff"
        return response


