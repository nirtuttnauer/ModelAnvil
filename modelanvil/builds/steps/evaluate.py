from __future__ import annotations

from statistics import median

from modelanvil.builds import asking, needs, progress, verdicts
from modelanvil.builds.progress import StepError
from modelanvil.builds.steps.base import Step


def base_instructions(spec):
    """What the base model is told on the blind test. The trained model gets the bare message, as it will in use;
    the base model gets the job spelled out, so the verdict answers "is training worth it over prompting?"."""
    from modelanvil.builds.pipeline import brief_for  # goes to steps/ with the steps that write, and then this is an ordinary import
    brief = brief_for(spec)
    if brief['mode'] == 'label':
        return (f'Sort the user\'s message into exactly one of these labels: {", ".join(brief["labels"])}. '
                'Reply with the label only, nothing else.')
    parts = [f'You are an assistant with this job: {brief["task"].strip()}']
    if brief.get('rules', '').strip():
        parts.append(f'Follow these rules exactly:\n{brief["rules"].strip()}')
    return '\n\n'.join(parts)


def measured_speed(build, timings, device):
    """How long the trained model took on the blind test, beside the speed that was asked for."""
    from modelanvil.runners.training.hardware import cpu_brand
    return {'requested_ms': build.spec['latency_ms'], 'median_ms': max(1, round(median(timings) * 1000)), 'answers': len(timings),
            'computer': cpu_brand() or 'this computer', 'device': device or 'cpu'}


def finish_preview(build, answers):
    """Replies and extraction: keep both answers for a person to compare. No score, verdict or percentage is stored."""
    from modelanvil.runners.model_spec import PREVIEW_REASON
    cases = [{**case, **{f'{side}_answer': reply for side, reply in zip(answers, replies, strict=True)}}
             for case, *replies in zip(build.test_cases, *answers.values(), strict=True)]
    build.result = {**build.result, 'cases': cases, 'preview': {'cases': len(cases), 'reason': PREVIEW_REASON[build.spec['task']]}}
    progress.move_on(build, 'evaluate', note=f'{"All three" if "compared" in answers else "Both"} models answered {len(cases)} test cases. Compare the answers; a preview gets no score.')


class Evaluate(Step):
    """Ask every model the blind test and compare the answers."""
    id = 'evaluate'
    title = 'Score against the base model'
    preview_title = 'Answer the blind test side by side'
    heavy = True

    def run(self, build, ctx):
        from modelanvil.runners.model_spec import is_preview
        trained, base = build.result.get('trained_model'), build.result.get('base_model')
        if not trained or not base:
            raise StepError('The trained or base model is missing, so the blind test cannot run.')
        if not build.result.get('answers'):
            needs.wait_for_disk(build, 'evaluate')
        compared, learned = opponent(build), build.result.get('fixes') or []
        limit = asking.answer_tokens([*build.test_cases, *({'expected': fix['answer']} for fix in learned)])
        instructions = base_instructions(build.spec)
        # Both models answer on the same device, also when a restart comes between their answers.
        moved = bool(build.result.get('answers_on_cpu'))
        place = {'device': None if moved else asking.gpu_for(ctx, base, trained), 'moved': moved}
        timings = list(build.result.get('answer_seconds') or [])
        prompts = [[{'role': 'user', 'content': case['input']}] for case in build.test_cases]
        system = {'role': 'system', 'content': instructions}
        # One model at a time, all its answers in a row: each model is loaded once instead of once per question. Every version gets
        # the bare message, as in use. The corrections a version learned are asked last and never count in the blind test.
        questions = [('base', base, 'Base model', [[system, *prompt] for prompt in prompts])]
        if compared:
            questions.append(('compared', compared['model'], f'Version {compared["version"]}' if compared['version'] else 'The live version', prompts))
        questions.append(('trained', trained, 'Your model', prompts))
        if learned:
            questions.append(('learned', trained, 'Your model, on the corrections it learned', [[{'role': 'user', 'content': fix['input']}] for fix in learned]))
        sides = [(side, title, messages, asking.chat_with(ctx, model, place=place, beat=lambda: progress.renew(build), timings=timings if side == 'trained' else None))
                 for side, model, title, messages in questions]
        answers = {**{side: [] for side, *_ in sides}, **(build.result.get('answers') or {})}
        while unfinished := next((side for side in sides if len(answers[side[0]]) < len(side[2])), None):
            side, title, messages, ask = unfinished
            reply = ask(messages[len(answers[side])], limit, 0.0)
            if place['moved'] and not moved:
                # Answers from the GPU can't be compared with answers from the CPU, so every model starts over there.
                moved, answers = True, {side: [] for side, *_ in sides}
                timings.clear()
            else:
                answers[side].append(reply)
            progress.mark(build, 'evaluate', 'running', f'{title}: {len(answers[side])} of {len(messages)} {"answered" if side == "learned" else "test cases answered"}.{asking.ON_CPU if moved else ""}')
            build.result = {**build.result, 'answers': answers, 'answers_on_cpu': moved, 'answer_seconds': timings}
            build.save(update_fields=['result', 'steps', 'updated_at'])
        for key in ('answers', 'answers_on_cpu', 'answer_seconds'):
            build.result.pop(key, None)
        if build.spec.get('latency_ms') and timings:
            build.result = {**build.result, 'speed': measured_speed(build, timings, place['device'])}
        learned_answers, unscored = answers.pop('learned', []), is_preview(build.spec['task'])
        if learned:
            rows = [{**fix, **verdicts.scored(build.spec, fix['answer'], {'trained': reply}, unscored)} for fix, reply in zip(learned, learned_answers, strict=True)]
            build.result = {**build.result, 'learned': {'asked': len(rows), 'right': None if unscored else sum(row['trained_passed'] for row in rows), 'cases': rows}}
        if unscored:
            finish_preview(build, answers)
            return
        cases = [{**case, **verdicts.scored(build.spec, case['expected'], dict(zip(answers, replies, strict=True)))}
                 for case, *replies in zip(build.test_cases, *answers.values(), strict=True)]
        build.result = {**build.result, 'evaluation': {**verdicts.verdict(cases), 'base_instructions': instructions}, 'cases': cases}
        build.result.pop('comparing_again', None)
        progress.move_on(build, 'evaluate', note=verdicts.evaluation_note(verdicts.evaluation_of(build)))


def opponent(build):
    """The earlier version a next version is compared with, ``{'kind', 'model', 'version'}``, or None for a first version.

    When that model was deleted since, the base model is the comparison that is left, and the result says so."""
    from modelanvil.runners.models import ModelVersion
    compared = build.result.get('compared') or {}
    if compared.get('model') and not ModelVersion.all_objects.filter(tenant_id=build.tenant_id, model_version_id=compared['model']).exists():
        build.result = {**build.result, 'compared': {**compared, 'model': None, 'missing': True}}
        if 'answers' in build.result:
            build.result['answers'] = {side: rows for side, rows in build.result['answers'].items() if side != 'compared'}
    return build.result['compared'] if (build.result.get('compared') or {}).get('model') else None
