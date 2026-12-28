"""What a correction to a model's answer has to fit: the labels the model may answer with, and the blind test it must not repeat.

A report names the model version that answered. The build behind that version knows both, so nothing is stored twice.
"""
from __future__ import annotations

from modelanvil.builds import fixed_tests
from modelanvil.builds.models import ModelBuild
from modelanvil.builds.own_data import SORTING
from modelanvil.builds.teacher import is_copy, same_words


def builds_behind(version_pks):
    """``{model version pk: the build that made it}`` in two queries, however many versions there are."""
    from modelanvil.runners.models import TrainingRun
    made = {}
    runs = TrainingRun.all_objects.filter(output_model_version__in={pk for pk in version_pks if pk}).order_by('created_at')
    versions = {str(run_id): (tenant, version) for run_id, tenant, version in runs.values_list('run_id', 'tenant_id', 'output_model_version')}
    for build in ModelBuild.all_objects.filter(training_run__in=versions).select_related('project').order_by('created_at').only(
            'tenant_id', 'project', 'name', 'spec', 'training_run', 'test_version', 'test_cases'):
        tenant, version = versions[build.training_run]
        if build.tenant_id == tenant:
            made[version] = build
    return made


def builds_for(reports):
    """``{report pk: build}`` for failure reports whose model a build made.

    The version a deployment serves now comes first: the next version learns today's labels, not those of a replaced one."""
    serving = {row.pk: row.deployment.model_version_id if row.deployment else None for row in reports}
    made = builds_behind([*serving.values(), *(row.model_version_id for row in reports)])
    found = {row.pk: made.get(serving[row.pk]) or made.get(row.model_version_id) for row in reports}
    return {pk: build for pk, build in found.items() if build}


def label_in(text, labels):
    """The label this answer is, whatever its capitals, or None."""
    said = text.strip().strip('."\'').casefold()
    return next((label for label in labels if label.casefold() == said), None)


def answers(build, reply):
    """``{'labels', 'given'}`` when the model may only answer with labels, else None. ``given`` is None when the reply is not one of
    them, because the model made something up or because the label was removed since."""
    if build is None or build.spec['task'] not in SORTING:
        return None
    return {'labels': list(build.spec['labels']), 'given': label_in(reply, build.spec['labels'])}


def repeats_test(build, messages):
    """Why these messages can't be trained on: ``{'exact', 'case', 'test', 'version'}`` of the blind case they repeat, or None.

    Every version of the model's test counts, the one the build was scored on first, as when training rows are chosen."""
    tests = [(version.suite.name, version.revision_no, [(case['case_id'], case['input_prompt']) for case in version.cases])
             for version in fixed_tests.of_model(build.project, build.name, build.test_version_id)]
    if not build.test_version_id:  # scored before approved tests were kept as versions, or approval is still open
        tests.insert(0, (f'Blind test of {build.name}', None, [(case.get('id') or f'c{n}', case['input']) for n, case in enumerate(build.test_cases, start=1)]))
    near = None
    for name, number, cases in tests:
        for case_id, asked in cases:
            for message in messages:
                if same_words(message, asked):
                    return {'exact': True, 'case': case_id[1:], 'test': name, 'version': number}
                if near is None and is_copy(message, asked):
                    near = {'exact': False, 'case': case_id[1:], 'test': name, 'version': number}
    return near


def refusal(match):
    """What the person is told instead of saving the correction, with the way to test it."""
    where = f'case {match["case"]} of "{match["test"]}"' + (f', version {match["version"]}' if match['version'] else '')
    if match['exact']:
        return (f'This message is {where}, so the model may not train on it: the test only counts when training never saw it. '
                'If the test expects the wrong answer, start the next build with this test and correct the case before you approve it. '
                'That makes the next version of the test.')
    return (f'This message is nearly the same as {where}, so the model may not train on it: the test only counts when training never saw it. '
            'To test it as well, start the next build with this test and choose Add a case before you approve it. That makes the next version of the test.')
