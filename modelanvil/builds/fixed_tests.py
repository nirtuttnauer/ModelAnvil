"""Fixed versions of blind tests, so this month's model can be compared with last month's on the same questions.

Approving a test saves its cases as an ``EvaluationSuiteVersion`` (docs/decisions/004-blind-test-versions.md) with a digest
of the cases. A version never changes; approving an edited test makes the next version. Builds point at the version they
were scored on, and later builds of the same model keep every version's cases out of their training examples.
"""
from __future__ import annotations

import hashlib

from django.db.models import Exists, OuterRef, Q

from modelanvil.builds import blind_test
from modelanvil.builds.models import BuiltModel, ModelBuild

SCHEMA = 'blind_test_v1'
FRESH_AFTER = 5  # a test that has scored this many models has steered enough choices to need new cases


class VersionError(ValueError):
    pass


def digest(cases):
    """The digest of what a test asks and expects. Passports use the same one (``cases_digest``)."""
    from modelanvil.runners.passport import canonical
    frozen = [{'input': case.get('input'), 'expected': case.get('expected')} for case in cases]
    return 'sha256:' + hashlib.sha256(canonical({'cases': frozen})).hexdigest()


def versions(project):
    from modelanvil.runners.models import EvaluationSuiteVersion
    return EvaluationSuiteVersion.all_objects.filter(tenant_id=project.tenant_id, project=project, schema_id=SCHEMA).select_related('suite')


def cases_of(version):
    """A version's cases as a build keeps them."""
    return [{'id': case['case_id'], 'input': case['input_prompt'], 'expected': case['expected_output'], 'target': case['target'],
             'author': case['author']} for case in version.cases]


def _tests_of(project, name):
    """The suites that hold tests of this model: every one a build with this name in the project was scored on."""
    return ModelBuild.all_objects.filter(project=project, name=name, test_version__isnull=False).values('test_version__suite')


def _suite_for(build):
    from modelanvil.runners.models import EvaluationSuite, EvaluationSuiteVersion
    if build.test_version_id:
        return build.test_version.suite
    # Only this model's own suite: an earlier build may have been scored on another model's test, which stays that model's.
    # A suite belongs to the model of its oldest version. That is not always number 1, because a deleted build takes its test along.
    older = EvaluationSuiteVersion.all_objects.filter(suite=OuterRef('suite'), revision_no__lt=OuterRef('revision_no'))
    earlier = versions(build.project).filter(~Exists(older), origin__model=build.name).order_by('-created_at').first()
    if earlier:
        return earlier.suite
    name = f'Blind test of {build.name}'
    if EvaluationSuite.all_objects.filter(tenant_id=build.tenant_id, name=name).exists():
        name = f'{name} ({str(build.build_id)[-12:]})'  # suite names are unique in a workspace, model names are not
    return EvaluationSuite.all_objects.create(tenant_id=build.tenant_id, project=build.project, name=name,
                                              description='Approved blind tests of this model. Each version is fixed.')


def freeze(build):
    """Save the approved test as a version and point the build at it. Approving a test nobody changed gives the same version."""
    from modelanvil.builds.verdicts import scorer_config
    from modelanvil.runners.models import EvaluationSuiteVersion
    cases = blind_test.numbered(build.test_cases)
    suite, approved = _suite_for(build), digest(cases)
    same = suite.versions.filter(digest=approved).first()
    if same is None:
        latest = suite.versions.order_by('-revision_no').first()
        same = EvaluationSuiteVersion.all_objects.create(
            tenant_id=build.tenant_id, project=build.project, suite=suite, revision_no=latest.revision_no + 1 if latest else 1,
            schema_id=SCHEMA, scorer_type=build.spec['metric'], scorer_config=scorer_config(build.spec), protected_role='protected_eval', digest=approved,
            cases=[{'case_id': case['id'], 'input_prompt': case['input'], 'expected_output': case['expected'], 'target': case['target'],
                    'author': case.get('author', 'teacher'), 'source_group_id': f'{build.build_id}:{case["id"]}'} for case in cases],
            origin={'model': build.name, 'build': str(build.build_id), 'task': build.spec['task'], 'metric': build.spec['metric'], 'labels': build.spec['labels'],
                    'approved_by': build.approved_by, 'approved_at': build.approved_at.isoformat() if build.approved_at else None})
    build.test_version = same
    BuiltModel.all_objects.filter(pk=build.model_id).update(test_version=same)
    return same


def find(project, version_id, spec):
    """The version a new build asked for, or a refusal that says why it does not fit the job."""
    version = versions(project).filter(suite_version_id=version_id).first()
    if version is None:
        raise VersionError('This test version is not in this project.')
    mine, theirs = version.origin, spec
    if mine['task'] != theirs['task'] or mine['metric'] != theirs['metric']:
        raise VersionError(f'This test was made for another kind of job ({mine["task"]}), so it cannot score this one ({theirs["task"]}).')
    if {label.casefold() for label in mine['labels']} != {label.casefold() for label in theirs['labels']}:
        raise VersionError(f'This test uses the labels {", ".join(mine["labels"])}, but this model has {", ".join(theirs["labels"])}. '
                           'Choose the same labels or write a new test.')
    return version


def of_model(project, name, version_id):
    """The fixed tests of the model with this name and the test it is scored on, in all their versions, that one first."""
    fixed = versions(project).filter(Q(suite__in=_tests_of(project, name)) | Q(suite__versions=version_id)).distinct()
    return sorted(fixed, key=lambda version: (version.pk != version_id, -version.revision_no))


def asked(project, name, version_id):
    """Every message those tests ask."""
    return [case['input_prompt'] for version in of_model(project, name, version_id) for case in version.cases]


def kept_apart(build):
    """Every message this model's training must not repeat: its own test's, and those of all versions of its earlier tests."""
    return [case['input'] for case in build.test_cases] + asked(build.project, build.name, build.test_version_id)


def times_used(version):
    """How many models this version has scored, in builds and on the Evaluate page."""
    return ModelBuild.all_objects.filter(test_version=version, result__has_key='evaluation').count() + version.runs.filter(status='completed').count()


def view(version):
    used = times_used(version)
    return {'id': str(version.suite_version_id), 'name': version.suite.name, 'model': version.origin['model'], 'version': version.revision_no, 'cases': version.cases_count,
            'task': version.origin['task'], 'metric': version.origin['metric'], 'labels': version.origin['labels'], 'digest': version.digest,
            'approved_by': version.origin['approved_by'], 'approved_at': version.origin['approved_at'], 'used': used, 'add_fresh_cases': used >= FRESH_AFTER}
