"""Deleting a chat with its comparisons and the pictures in it (``modelanvil.ops.deletion``)."""
from __future__ import annotations

import json
import re

from modelanvil.artifacts.removal import SHOWS, file_unit
from modelanvil.ops.deletion import Plan, Unit, rows

KIND = 'conversation'
UUID = re.compile(r'[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}')


def reviewed(conversation) -> list[str]:
    """The reviews that hold a comparison from this chat. They keep it, because people judge or judged it there."""
    return sorted(set(rows('runners.ChatComparison').filter(conversation=conversation, review_campaign__isnull=False).values_list('review_campaign__name', flat=True)))


def stop(deletion) -> None:
    """Nothing works on a chat by itself."""


def remove(deletion):
    conversation = rows('runners.ChatConversation').select_for_update().filter(tenant_id=deletion.tenant_id, conversation_id=deletion.target).first()
    if conversation is None:
        return [], {}
    comparisons = rows('runners.ChatComparison').filter(conversation=conversation, review_campaign=None)
    chat = Unit('conversation', ids={str(conversation.conversation_id)}).add('runners.ChatConversation', [conversation.pk])
    chat.add('runners.ChatComparison', comparisons.values_list('pk', flat=True))
    # A picture was uploaded for the chat that shows it. The plan keeps it when anything else uses it.
    named = set(UUID.findall(json.dumps([conversation.messages, conversation.configuration, *comparisons.values_list('messages', flat=True)])))
    pictures = rows('artifacts.Artifact').filter(tenant_id=deletion.tenant_id, project=conversation.project, artifact_id__in=named, object_key__startswith='uploads/')
    units = [chat, *map(file_unit, pictures)]
    # Whatever names the chat (an example someone saved from it, for example) has its own copy of the words, so nothing holds the chat back.
    plan = Plan(deletion.tenant_id, units, needing=SHOWS)
    if 0 in plan.kept:
        plan = Plan(deletion.tenant_id, units, ignore=frozenset(plan.kept[0]), needing=SHOWS)
    files, _ = plan.remove()
    return files, {'files': len(files)}
