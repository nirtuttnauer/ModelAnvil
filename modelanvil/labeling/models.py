"""Labeling rooms: a team answers one question about many items (text, images, SVG drawings, video, audio).

Every person's answer is its own row, so nobody overwrites a teammate. The room compares the answers and settles an item
when they agree, or asks the team to talk about it when they don't. See docs/engineering/team-labeling.md.
"""
from __future__ import annotations

from django.db import models
from django.db.models import Q

from modelanvil.core.ids import uuid7
from modelanvil.core.models import TenantContextModel


class LabelRoom(TenantContextModel):
    class Tool(models.TextChoices):
        CHOOSE = "choose", "Choose a label"
        MARK = "mark", "Mark parts"
        WRITE = "write", "Write an answer"

    room_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey("identity.Project", on_delete=models.PROTECT, null=True, blank=True, related_name="label_rooms")
    name = models.CharField(max_length=120)
    question = models.CharField(max_length=500)
    tool = models.CharField(max_length=16, choices=Tool.choices, default=Tool.CHOOSE)
    labels = models.JSONField(default=list, blank=True)
    several = models.BooleanField(default=False)  # more than one label may fit an item (choose)
    guide = models.TextField(blank=True, default="")
    decisions = models.JSONField(default=list, blank=True)  # what the team agreed on while talking: [{text, item, by}]
    answers_needed = models.PositiveSmallIntegerField(default=1)
    # The live round everyone answers at once, or empty. See modelanvil/labeling/together.py.
    together = models.JSONField(default=dict, blank=True)
    # The model that suggests answers, and whose browser is asking it now, or empty. See modelanvil/labeling/suggesting.py.
    helper = models.JSONField(default=dict, blank=True)
    created_by = models.CharField(max_length=120, blank=True, default="")

    def __str__(self) -> str:
        return f"Labeling room {self.room_id}"


class LabelItem(TenantContextModel):
    class Kind(models.TextChoices):
        TEXT = "text", "Text"
        IMAGE = "image", "Image"
        SVG = "svg", "SVG drawing"
        VIDEO = "video", "Video"
        AUDIO = "audio", "Audio"

    class State(models.TextChoices):
        OPEN = "open", "Waiting for answers"
        TALK = "talk", "Answers differ"
        AGREED = "agreed", "Answers agree"
        DECIDED = "decided", "Decided by the team"

    item_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    room = models.ForeignKey(LabelRoom, on_delete=models.CASCADE, related_name="items")
    number = models.PositiveIntegerField()
    kind = models.CharField(max_length=8, choices=Kind.choices)
    name = models.CharField(max_length=255, blank=True, default="")
    text = models.TextField(blank=True, default="")  # the text itself, or the cleaned SVG
    artifact = models.ForeignKey("artifacts.Artifact", on_delete=models.PROTECT, null=True, blank=True, related_name="label_items")
    digest = models.CharField(max_length=64)
    width = models.PositiveIntegerField(null=True, blank=True)
    height = models.PositiveIntegerField(null=True, blank=True)
    state = models.CharField(max_length=8, choices=State.choices, default=State.OPEN)
    final = models.JSONField(null=True, blank=True)
    settled_by = models.CharField(max_length=120, blank=True, default="")
    # What a model suggested: {value, by, basis, fixes}. ``doubt`` is 1 when it was sure, 2 when it was not, 0 without a usable suggestion.
    suggestion = models.JSONField(null=True, blank=True)
    doubt = models.PositiveSmallIntegerField(default=0)
    # A check item's known expected answer (cleaned with answers.clean), or None for an ordinary item.
    check_answer = models.JSONField(null=True, blank=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=("room", "number"), name="label_item_room_number_uniq"),
            models.UniqueConstraint(fields=("room", "digest"), name="label_item_room_digest_uniq"),
        ]
        indexes = [models.Index(fields=("room", "state", "number"), name="label_item_queue_idx")]

    def __str__(self) -> str:
        return f"Item {self.number} ({self.kind}, {self.state})"


class LabelAnswer(TenantContextModel):
    """One person's answer to one item. ``first`` is what they said before they saw anybody else's."""

    item = models.ForeignKey(LabelItem, on_delete=models.CASCADE, related_name="answers")
    person = models.CharField(max_length=64)
    person_name = models.CharField(max_length=120, blank=True, default="")
    value = models.JSONField(default=dict)
    first = models.JSONField(default=dict)
    led = models.BooleanField(default=False)  # this person had seen a model's suggestion before their first answer

    class Meta:
        constraints = [models.UniqueConstraint(fields=("item", "person"), name="label_answer_item_person_uniq")]

    def __str__(self) -> str:
        return f"Answer to item {self.item_id}"


class LabelTurn(TenantContextModel):
    """An item somebody has open right now, so the next person gets a different one."""

    item = models.ForeignKey(LabelItem, on_delete=models.CASCADE, related_name="turns")
    person = models.CharField(max_length=64)
    until = models.DateTimeField(db_index=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=("item", "person"), name="label_turn_item_person_uniq")]

    def __str__(self) -> str:
        return f"Turn on item {self.item_id}"


class LabelGlimpse(TenantContextModel):
    """Somebody saw a model's suggestion for an item before they answered it."""

    item = models.ForeignKey(LabelItem, on_delete=models.CASCADE, related_name="glimpses")
    person = models.CharField(max_length=64)

    class Meta:
        constraints = [models.UniqueConstraint(fields=("item", "person"), name="label_glimpse_item_person_uniq")]

    def __str__(self) -> str:
        return f"Glimpse of item {self.item_id}"


class LabelComment(TenantContextModel):
    comment_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    item = models.ForeignKey(LabelItem, on_delete=models.CASCADE, related_name="comments")
    person = models.CharField(max_length=64)
    person_name = models.CharField(max_length=120, blank=True, default="")
    text = models.TextField()

    class Meta:
        constraints = [models.CheckConstraint(condition=~Q(text=""), name="label_comment_has_text")]

    def __str__(self) -> str:
        return f"Comment on item {self.item_id}"
