from __future__ import annotations

from modelanvil.builds import asking, homes, progress, verdicts
from modelanvil.builds.progress import StepError
from modelanvil.builds.steps.base import Step
from modelanvil.core.decision_report import BETTER, NO_CLEAR_DIFFERENCE


class Deploy(Step):
    """Put a model live when its blind test showed that it is better and the person asked for that."""
    id = 'deploy'
    title = 'Deploy'

    def run(self, build, ctx):
        from modelanvil.agent_access import tools
        from modelanvil.agent_access.tools import ToolError
        from modelanvil.runners.model_spec import is_preview
        if build.result.get('compared'):  # whatever the policy says and whoever started it
            progress.move_on(build, 'deploy', 'skipped', f'Version {build.version} is ready to try. It goes live only when a person chooses it.')
            return
        if is_preview(build.spec['task']):
            progress.move_on(build, 'deploy', 'skipped', 'Not live: this job is a preview, so the build never puts it live. Compare the answers, then make it live if you like them.')
            return
        outcome = (verdicts.evaluation_of(build) or {}).get('outcome')
        if outcome != BETTER:
            progress.move_on(build, 'deploy', 'skipped', verdicts.HELD_BACK.get(outcome, verdicts.HELD_BACK[NO_CLEAR_DIFFERENCE]))
            return
        if build.deploy_policy == 'never':
            progress.move_on(build, 'deploy', 'skipped', 'Not live. Your apps get it only when a person chooses it.')
            return
        try:
            name = homes.serving_name(build.model)
        except homes.NameTaken as exc:
            progress.move_on(build, 'deploy', 'skipped', f'Not live: {exc}')
            return
        if not _serving(build, name):  # a runner that stopped right after deploying does not deploy, or say so in the history, twice
            try:
                tools.deploy_model(ctx, {'name': name, 'model_version': build.result['trained_model'], **asking.request_settings(build.test_cases)})
            except ToolError as exc:
                raise StepError(exc.message) from None
        build.result = {**build.result, 'deployment': name}
        progress.move_on(build, 'deploy', note=f'Serving as "{name}". The previous version stays one click away.')


def _serving(build, name):
    """Whether this name already serves the model it trained."""
    from modelanvil.runners.models import ModelDeployment
    served = ModelDeployment.all_objects.filter(tenant_id=build.tenant_id, project_id=build.project_id, name=name).select_related('model_version').first()
    return served is not None and str(served.model_version.model_version_id) == build.result['trained_model']


def use_anyway(build, *, actor):
    """Serve a finished build that was held back, because a person chose to. The outcome stays on record."""
    from modelanvil.runners import deployments
    from modelanvil.runners.capabilities import model_capabilities
    from modelanvil.runners.models import ModelVersion
    outcome = (verdicts.evaluation_of(build) or {}).get('outcome')
    version = ModelVersion.all_objects.select_related('model').filter(
        tenant_id=build.tenant_id, model_version_id=build.result.get('trained_model')).first()
    if version is None:
        raise ValueError('The trained model is no longer in this project.')
    chat = model_capabilities(version)['chat']
    if not chat['eligible']:
        raise ValueError(f'This model cannot answer chat requests yet: {chat["reason"]}')
    name = homes.serving_name(build.model)
    item, _ = deployments.deploy(tenant=build.tenant_id, project=build.project, name=name, version=version, actor=actor,
                                 unproven=outcome if outcome != BETTER else '', **asking.request_settings(build.test_cases))
    build.result = {**build.result, 'deployment': name, 'used_anyway': outcome}
    progress.mark(build, 'deploy', 'done', f'Serving as "{name}" because a person chose to. Blind test: {verdicts.OUTCOME_WORDS[outcome].lower()}.')
    build.save(update_fields=['result', 'steps', 'updated_at'])
    return item
