"""The optional limit for builds nobody uses. It is off until an administrator sets a number of days.

A build counts as unused when it isn't working, nothing was done with it and its model answered nothing for that long.
A model that is live, on trial, or that a deployment can go back to is never removed, and neither is one that anything
else still needs.

Nothing goes without a warning. ``coming()`` lists what is due within a week, the overview shows it, and
``ModelBuild.removal_shown_at`` is when an administrator had it on screen. A build goes at the earliest seven days after
that, so a computer that was off, or an app nobody opened, removes nothing. Using or keeping the build starts over.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from django.db import transaction
from django.db.models import F, Max, Q
from django.utils import timezone

from modelanvil.builds import pipeline, removal
from modelanvil.builds.models import ModelBuild
from modelanvil.core.models import Deletion, ProjectPrivacyPolicy, record_system_audit
from modelanvil.ops import deletion
from modelanvil.ops.deletion import rows

NOTICE = timedelta(days=7)
DAYS = (30, 365)  # the shortest and the longest limit


def limit(project_id) -> int | None:
    return ProjectPrivacyPolicy.all_objects.filter(project=project_id).values_list('unused_build_days', flat=True).first()


def last_used(build) -> datetime:
    """The last time a person or the build itself changed it, or its model answered."""
    answered = rows('runners.InferenceRequest').filter(tenant_id=build.tenant_id, model_version=build.output_version_id).aggregate(
        at=Max('created_at'))['at'] if build.output_version_id else None
    return max(at for at in (build.updated_at, build.finished_at, answered) if at)


def _needed(build, now) -> bool:
    if build.status in ('queued', 'running') or pipeline.claimed(build, now) or removal.serving(build):
        return True
    if build.output_version_id:
        version = str(build.output_version.model_version_id)
        if rows('runners.ModelDeployment').filter(tenant_id=build.tenant_id, history__icontains=version).exists():
            return True
    # A test is shared by the versions of one model, and staying behind is all that happens to it.
    return any(unit.kind != 'test' for unit, _ in removal.plan_for(build).staying)


def _idle(project_id, days: int, now) -> list[tuple[ModelBuild, datetime]]:
    """The builds unused for ``days`` or longer that nothing needs, with their last use."""
    going = Deletion.all_objects.filter(project=project_id, kind=removal.KIND).exclude(state=Deletion.State.REFUSED).values('target')
    builds = ModelBuild.all_objects.filter(project=project_id, updated_at__lte=now - timedelta(days=days)).exclude(
        status__in=('queued', 'running')).exclude(build_id__in=going).select_related('model', 'output_version').order_by('pk')
    found = ((build, last_used(build)) for build in builds)
    return [(build, used) for build, used in found if used <= now - timedelta(days=days) and not _needed(build, now)]


def would_go(project_id, days: int) -> int:
    """How many builds a limit of ``days`` would give notice of today."""
    return len(_idle(project_id, days, timezone.now()))


def _shown(build, used) -> datetime | None:
    """When the warning was on screen, unless the build was used after it."""
    return build.removal_shown_at if build.removal_shown_at and build.removal_shown_at >= used else None


def coming(project_id) -> list[dict]:
    """What the limit removes next: everything due within the notice period, first to go first."""
    now, days = timezone.now(), limit(project_id)
    if not days:
        return []
    found = [{'build_id': str(build.build_id), 'name': build.model.name, 'version': build.version, 'last_used': used,
              'removed_after': max(used + timedelta(days=days), (_shown(build, used) or now) + NOTICE)}
             for build, used in _idle(project_id, days - NOTICE.days, now)]
    return sorted(found, key=lambda item: (item['removed_after'], item['build_id']))


def shown(project_id, build_ids) -> int:
    """An administrator has the warning about these builds on screen. The first time counts."""
    now, days, count = timezone.now(), limit(project_id), 0
    if not days:
        return 0
    for build, used in _idle(project_id, days - NOTICE.days, now):
        if str(build.build_id) in build_ids and _shown(build, used) is None:
            count += ModelBuild.all_objects.filter(pk=build.pk).update(removal_shown_at=now)
    return count


def keep(project_id, build_id) -> bool:
    """Start the time over, as if the build was used now."""
    return bool(ModelBuild.all_objects.filter(project=project_id, build_id=build_id).update(updated_at=timezone.now(), removal_shown_at=None))


def set_limit(project, days: int | None) -> None:
    """Another limit makes the dates in earlier warnings wrong, so everything is announced again."""
    ProjectPrivacyPolicy.all_objects.filter(project=project).update(unused_build_days=days, updated_at=timezone.now())
    ModelBuild.all_objects.filter(project=project, removal_shown_at__isnull=False).update(removal_shown_at=None)


# -- the clean-up kind ----------------------------------------------------------------------------------------------
def due(tenant, now, after, size: int) -> list[int]:
    found = []
    for project_id, days in ProjectPrivacyPolicy.all_objects.filter(tenant_id=tenant, unused_build_days__isnull=False).values_list('project', 'unused_build_days'):
        announced = ModelBuild.all_objects.filter(Q(removal_shown_at__lte=now - NOTICE) & Q(removal_shown_at__gte=F('updated_at')), project=project_id)
        if announced.exists():
            found += [build.pk for build, used in _idle(project_id, days, now) if _goes(build, used, now)]
    return sorted(pk for pk in found if after is None or pk > after)[:size]


def _goes(build, used, now) -> bool:
    at = _shown(build, used)
    return at is not None and at <= now - NOTICE


def remove(ids, now) -> int:
    """Delete one build the way a person does, after looking at everything again."""
    with transaction.atomic():
        build = ModelBuild.all_objects.select_for_update().filter(pk=ids[0]).first()
        days = limit(build.project_id) if build else None
        if not days or not any(item.pk == build.pk and _goes(item, used, now) for item, used in _idle(build.project_id, days, now)):
            return 0
        begun = deletion.start(removal.KIND, build.build_id, build.project, {'source': False})
        removal.halt(build)
        record_system_audit('model_build.delete', 'model_build', build.build_id, tenant_id=build.tenant_id,
                            reason='Nobody used this build for longer than the limit set in Privacy and data',
                            input_snapshot={'unused_build_days': days})
    deletion.run(begun.pk)  # one that needs longer is carried on by deletion.run_open()
    begun.refresh_from_db()
    return int(begun.state != Deletion.State.REFUSED)
