"""What a build's blind test showed, in numbers and in words. The rule itself is in ``core/decision_report.py``."""
from __future__ import annotations

from modelanvil.builds.models import ModelBuild
from modelanvil.core.decision_report import BETTER, DECISIVE_CASES, NO_CLEAR_DIFFERENCE, TOO_FEW_CASES, WORSE, explain, judge, judge_counts, wilson_interval

OUTCOME_WORDS = {BETTER: 'Better than the base model', WORSE: 'Worse than the base model',
                 NO_CLEAR_DIFFERENCE: 'No clear difference', TOO_FEW_CASES: 'Too few cases to tell'}
# What a next version was compared with: the version that was live when it was compared, or the one it was built from when none was.
OPPONENTS = {'live': 'the live version', 'previous': 'the version before it', 'base': 'the base model'}


def versus(compared):
    """The version a next one is compared with, in words."""
    if not compared or not compared.get('model'):
        return OPPONENTS['base']
    number = compared['version']
    return (f'version {number}' + (', the live one' if compared['kind'] == 'live' else '')) if number else OPPONENTS[compared['kind']]


HELD_BACK = {
    WORSE: 'Not live: the trained model scored worse than the base model on the blind test.',
    NO_CLEAR_DIFFERENCE: 'Not live: the blind test found no clear difference from the base model.',
    TOO_FEW_CASES: f'Not live: the blind test had fewer than {DECISIVE_CASES} cases, too few to show whether training helped.',
}


def scorer_config(spec):
    if spec['metric'] == 'label':
        # Strict: the answer must BE the label (or start with it). A long reply that merely mentions the word fails,
        # because a sorter that rambles is not doing the job.
        return {'labels': list(spec['labels']), 'strict': True}
    return {'threshold': 1.0 if spec['metric'] == 'json_match' else 0.5}


def scored(spec, expected, answers, unscored=False):
    """Each model's answer to one question with whether it passed; only the answers for a job that gets no score."""
    from modelanvil.runners.task_metrics import score
    row = {}
    for side, answer in answers.items():
        row[f'{side}_answer'] = answer
        if not unscored:
            value, passed = score(answer, expected, spec['metric'], scorer_config(spec))
            row.update({f'{side}_passed': bool(passed), f'{side}_score': value})
    return row


def verdict(cases):
    """The shared outcome (core/decision_report.py) for a build's scored blind test, with every model's score.

    A next version is judged against the earlier version that answered the same cases (``compared``); how it did against
    the base model stays beside it as ``against_base``."""
    total = len(cases)
    sides = {side: [bool(c[f'{side}_passed']) for c in cases] for side in ('base', 'trained', 'compared')
             if side != 'compared' or (cases and all('compared_passed' in c for c in cases))}
    scores = {}
    for side, passed in sides.items():
        scores.update({f'{side}_passed': sum(passed), f'{side}_score': round(sum(passed) / total, 3) if total else None})
    first = judge(sides['trained'], sides['base'])
    if 'compared' not in sides:
        return {**first, **scores}
    return {**judge(sides['trained'], sides['compared']), **scores, 'against_base': first}


def evaluation_of(build):
    """The build's blind-test summary, or None: outcome, both scores with their ranges, and who wrote the test.

    Worked out from the saved cases each time, so a build that finished under an older rule reads the same as a new one."""
    result = build.result or {}
    saved = result.get('evaluation')
    if not saved:
        return None
    cases = result.get('cases') or []
    if cases:
        summary = {**saved, **verdict(cases)}
    else:
        summary = {**saved, **judge_counts(saved.get('wins', 0), saved.get('losses', 0), saved['cases'])}
    total = summary['cases']
    ranges = {f'{side}_range': wilson_interval(summary[f'{side}_passed'], total) if total else None
              for side in ('base', 'trained', 'compared') if f'{side}_passed' in summary}
    return {**summary, 'against': 'base', **against(result), 'reason': explain(summary), **ranges, **test_authors(cases)}


def against(result):
    """``{'against', 'against_version'}`` of a next version's result, or nothing for a build judged against the base model."""
    compared = result.get('compared') or {}
    return {'against': compared['kind'], 'against_version': compared['version']} if compared.get('model') else {}


def test_authors(cases):
    """Who wrote the blind cases. Builds saved before this was recorded say unknown instead of guessing."""
    counts = {author: sum(c.get('author') == author for c in cases) for author in ('teacher', 'person')}
    if not cases or sum(counts.values()) != len(cases):
        return {'test_author': 'unknown', 'test_authors': None}
    return {'test_author': 'both' if all(counts.values()) else 'teacher' if counts['teacher'] else 'person', 'test_authors': counts}


def versus_short(summary):
    return f'version {summary["against_version"]}' if summary['against_version'] else OPPONENTS[summary['against']]


def outcome_words(summary):
    words, other = OUTCOME_WORDS[summary['outcome']], OPPONENTS[summary.get('against', 'base')]
    return words.replace(OPPONENTS['base'], other)


def evaluation_note(summary):
    if summary.get('against', 'base') != 'base':
        return (f'{outcome_words(summary)}: {summary["trained_passed"]} of {summary["cases"]} passed, {versus_short(summary)} '
                f'{summary["compared_passed"]}, base model {summary["base_passed"]}. {summary["wins"]} newly right, {summary["losses"]} newly wrong.')
    return (f'{OUTCOME_WORDS[summary["outcome"]]}: {summary["trained_passed"]} of {summary["cases"]} passed, base model {summary["base_passed"]} '
            '(the base model was given the instructions; yours got the bare message).')


def build_of(run):
    """The build that started this training run, looked up inside the run's own workspace, or None."""
    return ModelBuild.all_objects.filter(tenant_id=run.tenant_id, training_run=str(run.run_id)).order_by('-created_at').first()


def maker(version):
    """The build that made this model, or None."""
    from modelanvil.runners.models import TrainingRun
    run = TrainingRun.all_objects.filter(tenant_id=version.tenant_id, output_model_version=version).order_by('-created_at').first()
    return build_of(run) if run else None


def unproven_outcome(build):
    """The blind-test outcome of a build (or None) when its model was not shown to be better, or ''.

    Deploying such a model is a person's choice, and the deployment history says so."""
    outcome = (evaluation_of(build) or {}).get('outcome') if build else None
    return outcome if outcome and outcome != BETTER else ''
