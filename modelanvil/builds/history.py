"""What the history keeps when a person decides something about a build: which teacher, and who receives the text.

Ids, counts and choices only. The history cannot be edited, so nothing that was described, written or uploaded may land in it.
"""
from __future__ import annotations

from modelanvil.builds import teachers
from modelanvil.core.models import record_audit


def facts(build):
    """The teacher of a build and where its text goes, for any event about it."""
    choice = teachers.recorded(build)
    return {'model_build': str(build.build_id),
            'teacher': {'where': choice['where'], 'model': choice.get('upstream_model') or choice.get('model', '')},
            'destination': {'where': teachers.OUTSIDE, 'provider': choice.get('provider', ''), 'host': choice.get('host', ''), 'receives': choice.get('receives', [])}
            if choice['where'] == teachers.OUTSIDE else {'where': teachers.NOT_RECORDED if choice['where'] == teachers.NOT_RECORDED else teachers.THIS_COMPUTER}}


def record(decision, build, **more):
    """One event for one decision, by the person or key behind the request being answered."""
    return record_audit(f'model_build.{decision}', 'model_build', build.build_id, input_snapshot={**facts(build), **more})
