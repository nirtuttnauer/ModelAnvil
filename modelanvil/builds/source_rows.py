"""The person's own rows a build started from, read from the exact dataset version it was started with."""
from __future__ import annotations

from contextlib import contextmanager

from modelanvil.builds import fixed_tests, own_data
from modelanvil.builds.progress import StepError
from modelanvil.core.tenancy import get_active_project, get_active_tenant, set_active_project, set_active_tenant


@contextmanager
def acting_for(build):
    """Read as this build's workspace and project. One runner serves every workspace, and the last build's must not linger.

    Keep it around single reads: views imported inside it would be tied to this one workspace."""
    before = get_active_tenant(), get_active_project()
    set_active_tenant(build.tenant_id)
    set_active_project(build.project_id)
    try:
        yield
    finally:
        set_active_tenant(before[0])
        set_active_project(before[1])


def examined(build, asked=None):
    """The rows of the exact dataset version this build was started from, examined for its spec."""
    from modelanvil.data.prepared import prepared_manifest
    from modelanvil.runners.training.managed import guided_limit, guided_tokenizer
    revision = build.source_revision
    if revision is None or revision.manifest_digest != build.source.get('manifest_digest'):
        raise StepError('The version of the examples this build was started from is no longer available.')
    try:
        with acting_for(build):
            prepared = prepared_manifest(revision)
    except (ValueError, OSError) as exc:
        raise StepError(f'The examples could not be read. {exc if isinstance(exc, ValueError) else ""}'.strip()) from None
    return own_data.examine(prepared, build.spec, guided_tokenizer(), asked=asked, limit=guided_limit())


def for_training(build):
    """``(train, repeated)``: the person's rows chosen for training, without those that repeat a case of any test of this model.

    The rest of such a row's group stays out with it, as when the test was set aside. A person may have corrected or added cases since the split, and an earlier build of this model may have been tested on a row."""
    chosen = set(build.result['split_rows']['train'])
    rows = [row for row in examined(build)['rows'] if row['id'] in chosen]
    repeats = own_data.repeating(rows, fixed_tests.kept_apart(build))
    tested = {row['group'] for row in rows if row['row'] in repeats}
    return [row for row in rows if row['group'] not in tested], [row for row in rows if row['group'] in tested]


def link_source(build, source):
    """Record which dataset version the training dataset was made from, so passports and lineage can say so."""
    from modelanvil.artifacts.models import DatasetRevision, LineageEdge
    made = DatasetRevision.all_objects.filter(pk=build.dataset_revision, tenant_id=build.tenant_id).first()
    if made and made.manifest_artifact_id and source.manifest_artifact_id:
        LineageEdge.all_objects.get_or_create(tenant_id=build.tenant_id, parent_artifact=source.manifest_artifact,
                                              child_artifact=made.manifest_artifact, relation='build_training_rows',
                                              defaults={'detail': {'build_id': str(build.build_id)}})
