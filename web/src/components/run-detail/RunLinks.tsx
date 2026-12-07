import { Disclosure, LinkButton } from '../ui';
import { resourceHash } from '../../api/resource-routes';
import { runHash } from '../../api/runs';
import { linkId, type RunDetail } from '../../api/run-detail';
import { t } from '../../i18n';

/** Every record this run pinned, produced or was executed under. */
export function RunLinks({ links }: { links: RunDetail['links'] }) {
  return <Disclosure summary={t('run.links')} variant="card">
    <div data-ui="actions">
      {links.job && <LinkButton href={runHash('job', linkId(links.job))}>{t('run.kind.job')}</LinkButton>}
      {links.training_run && <LinkButton href={runHash('training', linkId(links.training_run))}>{t('run.kind.training')}</LinkButton>}
      {links.output_model_version && <LinkButton href={resourceHash('model-version', linkId(links.output_model_version))}>{t('run.trainedModel')}</LinkButton>}
      {links.base_model_version && <LinkButton href={resourceHash('model-version', linkId(links.base_model_version))}>{t('train.form.baseModel')}</LinkButton>}
      {links.recovery_parent && <LinkButton href={runHash('training', linkId(links.recovery_parent))}>{t('run.parent')}</LinkButton>}
      {links.model_version && <LinkButton href={resourceHash('model-version', linkId(links.model_version))}>{t('run.modelVersion')}</LinkButton>}
      {links.dataset_revision && <LinkButton href={resourceHash('dataset-revision', linkId(links.dataset_revision))}>{t('train.form.datasetVersion')}</LinkButton>}
      {Array.isArray(links.evaluation_runs) && links.evaluation_runs.map((id, index) => <LinkButton key={id} href={runHash('evaluation', id)}>{t('run.evaluationNumber', { number: index + 1 })}</LinkButton>)}
      <LinkButton variant="quiet" href="#infrastructure">{t('nav.infrastructure')}</LinkButton>
      <LinkButton variant="quiet" href="#budgets">{t('nav.budgets')}</LinkButton>
      <LinkButton variant="quiet" href="#audit">{t('nav.audit')}</LinkButton>
    </div>
  </Disclosure>;
}
