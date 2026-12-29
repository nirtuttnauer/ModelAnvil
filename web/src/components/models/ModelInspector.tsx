import { useEffect, useState } from 'react';
import { Disclosure, KeyValueList, LinkButton, Select, StatusBadge } from '../ui';
import { InspectorPanel } from '../shared/InspectorPanel';
import { Identifier } from '../shared/Identifier';
import { resourceHash } from '../../api/resource-routes';
import { statusLabel } from '../../api/status';
import { formatParameters, taskLabel, versionsOf, type Model, type ModelVersion } from '../../api/models';
import { apiRequest } from '../../api/client';
import type { RowSources } from '../../api/passport';
import { WrittenBy } from './WrittenBy';
import { t } from '../../i18n';

const OPERATIONS = [['train', 'models.op.train'], ['evaluate', 'models.op.evaluate'], ['chat', 'models.op.chat']] as const;

/** Facts and actions for one model and the version chosen from it. */
export function ModelInspector({ model, versions, token, onClose }: { model: Model; versions: ModelVersion[]; token: string; onClose(): void }) {
  const own = versionsOf(model, versions);
  const [versionId, setVersionId] = useState('');
  const version = own.find(item => item.model_version_id === versionId) || own[0];
  const shown = version?.model_version_id;
  /** Null for a model that was not trained here: there is nothing to say about who wrote its rows. */
  const [writtenBy, setWrittenBy] = useState<{ recorded: RowSources | null } | null>(null);
  useEffect(() => {
    setWrittenBy(null);
    if (!shown) return;
    const controller = new AbortController();
    apiRequest<{ written_by: { recorded: RowSources | null } | null }>(`/api/v1/model-versions/${encodeURIComponent(shown)}/lineage/`, token, { signal: controller.signal })
      .then(found => { if (!controller.signal.aborted) setWrittenBy(found.written_by); }).catch(() => undefined);
    return () => controller.abort();
  }, [shown, token]);
  return <InspectorPanel title={model.name} eyebrow={t('train.summary.model')} onClose={onClose} focusOnOpen footer={<p className="muted">{t('models.registryNote')}</p>}>
    {model.description && <p>{model.description}</p>}
    <KeyValueList items={[
      { label: t('models.tasks'), value: model.intended_tasks.length ? model.intended_tasks.map(taskLabel).join(', ') : t('models.notDeclared') },
    ]} />
    {!own.length && <p className="muted">{t('models.noVersionsHint')}</p>}
    {own.length > 1 && <Select label={t('train.details.version')} value={version?.model_version_id ?? ''} onChange={event => setVersionId(event.target.value)}
      options={own.map(item => ({ value: item.model_version_id, label: `r${item.revision_no} · ${statusLabel(item.state)}` }))} />}
    {version && <>
      {own.length === 1 && <div data-ui="actions"><strong>{t('models.versionR', { revision: version.revision_no })}</strong><StatusBadge status={version.state} /></div>}
      <KeyValueList items={[
        { label: t('models.architecture'), value: version.architecture_ref || t('common.notReported') },
        { label: t('models.parameters'), value: formatParameters(version.parameters_count) },
        { label: t('models.license'), value: version.license_evidence || t('common.notReported') },
        ...OPERATIONS.map(([key, label]) => {
          const capability = version.capabilities?.[key];
          return { key, label: t(label), value: capability ? `${capability.eligible ? t('models.eligible') : t('models.unavailable')}${capability.reason ? ` · ${capability.reason}` : ''}` : t('models.compatibilityUnknown') };
        }),
      ]} />
      {writtenBy && <WrittenBy sources={writtenBy.recorded} id={version.model_version_id} />}
      <div data-ui="actions">
        <LinkButton variant="primary" href={`#training?model_version=${encodeURIComponent(version.model_version_id)}`}>{t('models.trainWith')}</LinkButton>
        <LinkButton href={`#chat?model_version=${encodeURIComponent(version.model_version_id)}`}>{t('models.op.chat')}</LinkButton>
        <LinkButton href={resourceHash('model-version', version.model_version_id)}>{t('data.openVersion')}</LinkButton>
      </div>
    </>}
    <Disclosure summary={t('models.technical')} variant="quiet"><KeyValueList items={[
      { label: t('models.modelId'), value: <Identifier value={model.model_id} label={t('models.modelId')} display="code" /> },
      ...(version ? [{ label: t('data.versionId'), value: <Identifier value={version.model_version_id} label={t('data.versionId')} display="code" /> }] : []),
    ]} /></Disclosure>
  </InspectorPanel>;
}
