import { shownModel, type BuiltVersionName } from '../api/model-names';
import { Button, DetailLayout, Disclosure, LinkButton, PropertiesPanel, Section, StatusBadge, TextControl, When } from '../components/ui';
import { Identifier } from '../components/shared/Identifier';
import { LineagePanel, type LineagePath } from '../components/shared/LineagePanel';
import { VersionChip } from '../components/shared/ResourcePicker';
import { useEffect, useState } from 'react';
import { apiRequest, errorMessage } from '../api/client';
import { handoffHash, resourceHash, type ResourceKind } from '../api/resource-routes';
import { runHash } from '../api/runs';
import { DataInspector } from '../components/shared/DataInspector';
import { ResourceState } from '../components/shared/ResourceState';
import { t } from '../i18n';
import './styles/ml-pages.css';
import { madeName } from '../api/made-names';

interface Lineage {
  training_runs: { run_id: string; recipe: string; status?: string; output_model_version?: string | null; dataset_revision: string | null; base_model_version: string | null; recovery_parent: string | null }[];
  evaluations?: { run_id: string; status: string }[]; releases?: { release_version_id: string; revision_no: number; status: string }[];
  rows?: Record<string, unknown>[]; total?: number; next_cursor?: number | null;
  capabilities?: { train: boolean; annotate: boolean; limits: string };
}
interface RecordDetail extends Record<string, unknown> {
  model_name?: string; built_version?: BuiltVersionName | null; dataset_name?: string; revision_no: number;
  capabilities?: { train: { eligible: boolean }; evaluate: { eligible: boolean }; chat: { eligible: boolean } };
}

export function ResourceDetailPage({ token, kind, id, refreshKey }: { token: string; kind: ResourceKind; id: string; refreshKey: number }) {
  const [record, setRecord] = useState<RecordDetail | null>(null), [lineage, setLineage] = useState<Lineage | null>(null);
  const [loading, setLoading] = useState(true), [error, setError] = useState<string | null>(null), [retry, setRetry] = useState(0);
  const [query, setQuery] = useState(''), [cursor, setCursor] = useState(0);
  const path = `/api/v1/${kind === 'model-version' ? 'model-versions' : 'dataset-revisions'}/${encodeURIComponent(id)}/`;
  useEffect(() => {
    const c = new AbortController(); setLoading(true); setError(null);
    Promise.all([apiRequest<RecordDetail>(path, token, { signal: c.signal }), apiRequest<Lineage>(path + (kind === 'model-version' ? 'lineage/' : `inspect/?cursor=${cursor}&query=${encodeURIComponent(query)}`), token, { signal: c.signal })])
      .then(([r, l]) => { if (!c.signal.aborted) { setRecord(r); setLineage(l); } })
      .catch(e => { if (!c.signal.aborted) setError(t('res.unavailable', { error: errorMessage(e) })); })
      .finally(() => { if (!c.signal.aborted) setLoading(false); });
    return () => c.abort();
  }, [token, path, kind, refreshKey, retry, query, cursor]);
  const paths: LineagePath[] = [];
  const shown = record ? shownModel(record) || madeName(record.dataset_name ?? '') || t('res.exact') : t('res.exact'), name = shown;
  const current = { kind: kind === 'model-version' ? t('res.kind.model') : t('res.kind.dataset'), name: shown, id, revision: record?.built_version ? undefined : record?.revision_no, href: resourceHash(kind, id) };
  for (const run of lineage?.training_runs || []) {
    const inputs: LineagePath['nodes'] = [];
    if (run.dataset_revision) inputs.push(run.dataset_revision === id ? current : { kind: t('res.kind.dataset'), name: t('res.pinnedDataset'), id: run.dataset_revision, href: resourceHash('dataset-revision', run.dataset_revision) });
    const execution = { kind: t('res.kind.training'), name: run.recipe, id: run.run_id, state: run.status, href: runHash('training', run.run_id) };
    const output = run.output_model_version || (kind === 'model-version' ? id : null);
    const outputNodes = output ? [output === id ? current : { kind: t('res.kind.model'), name: t('res.outputModel'), id: output, href: resourceHash('model-version', output) }] : [];
    paths.push({ label: t('res.path.training'), nodes: [...inputs, execution, ...outputNodes] });
    if (run.base_model_version) paths.push({ label: t('res.path.base'), nodes: [{ kind: t('res.kind.model'), name: t('res.pinnedBase'), id: run.base_model_version, href: resourceHash('model-version', run.base_model_version) }, execution] });
    if (run.recovery_parent) paths.push({ label: t('res.path.recovery'), nodes: [{ kind: t('res.kind.training'), name: t('res.parent'), id: run.recovery_parent, href: runHash('training', run.recovery_parent) }, execution] });
  }
  if (kind === 'model-version') {
    for (const run of lineage?.evaluations || []) paths.push({ label: t('res.path.evaluation'), nodes: [current, { kind: t('res.kind.evaluation'), name: t('res.recordedEvaluation'), id: run.run_id, state: run.status, href: runHash('evaluation', run.run_id) }] });
    for (const release of lineage?.releases || []) paths.push({ label: t('res.path.release'), nodes: [current, { kind: t('res.kind.release'), name: t('res.recordedRelease'), id: release.release_version_id, revision: release.revision_no, state: release.status, href: `#releases?release_version=${release.release_version_id}` }] });
  }
  const state = typeof record?.state === 'string' ? record.state : undefined;
  const actions = record && lineage ? [
    ...((kind === 'model-version' ? record.capabilities?.train.eligible : lineage.capabilities?.train) ? [{ href: handoffHash('training', kind, id), label: t('res.train') }] : []),
    ...(kind === 'model-version' && record.capabilities?.chat.eligible ? [{ href: handoffHash('chat', kind, id), label: t('res.chat') }] : []),
    ...(kind === 'model-version' && record.capabilities?.evaluate.eligible ? [{ href: handoffHash('evaluation', kind, id), label: t('res.evaluate') }] : []),
    ...(kind === 'model-version' && lineage.evaluations?.some(e => e.status === 'completed') ? [{ href: handoffHash('releases', kind, id), label: t('res.release') }] : []),
    ...(kind === 'dataset-revision' && lineage.capabilities?.annotate ? [{ href: handoffHash('annotation', kind, id), label: t('res.annotate') }] : []),
  ] : [];

  return <div className="ml-page">
    <Section title={record ? t('res.titleRevision', { name, n: String(record.revision_no) }) : name} description={kind === 'model-version' ? t('res.modelHint') : t('res.datasetHint')} actions={<LinkButton variant="quiet" href={kind === 'model-version' ? '#models' : '#datasets'}>{kind === 'model-version' ? t('res.backModels') : t('res.backDatasets')}</LinkButton>}>
      <ResourceState loading={loading && !record} error={error} onRetry={() => setRetry(v => v + 1)} />
      {record && lineage && <DetailLayout properties={<PropertiesPanel title={t('run.properties')} items={[
        { key: 'kind', label: t('res.prop.kind'), value: current.kind },
        { key: 'revision', label: t('res.prop.revision'), value: String(record.revision_no) },
        ...(state ? [{ key: 'state', label: t('res.prop.state'), value: <StatusBadge status={state} /> }] : []),
        ...(typeof record.created_at === 'string' ? [{ key: 'created', label: t('res.prop.created'), value: <When value={record.created_at} /> }] : []),
        { key: 'runs', label: t('res.prop.runs'), value: String(lineage.training_runs?.length ?? 0) },
        { key: 'id', label: t('res.prop.id'), value: <Identifier value={id} label={t('res.prop.id')} display="code" /> },
      ]} />}>
        <div data-ui="actions"><VersionChip {...current} state={state} /></div>
        {actions.length > 0 && <div data-ui="actions" aria-label={t('res.actions')}>{actions.map((action, index) => <LinkButton key={action.label} variant={index === 0 ? 'primary' : 'secondary'} href={action.href}>{action.label}</LinkButton>)}</div>}
        <p className="muted">{t('res.carry')}{lineage.capabilities?.limits ? ` ${lineage.capabilities.limits}` : ''}</p>
        <LineagePanel paths={paths} />
        {kind === 'dataset-revision' && <Section title={t('res.published', { n: String(lineage.total) })} level={3}>
          <TextControl label={t('res.search')} value={query} onChange={e => { setQuery(e.target.value); setCursor(0); }} />
          <DataInspector value={lineage.rows || []} />
          <div data-ui="actions"><Button type="button" disabled={!cursor} onClick={() => setCursor(Math.max(0, cursor-25))}>{t('res.prev')}</Button><Button type="button" disabled={lineage.next_cursor == null} onClick={() => setCursor(lineage.next_cursor!)}>{t('res.next')}</Button></div>
        </Section>}
        <Disclosure summary={t('res.raw')} variant="quiet">
          <DataInspector value={record} title={t('res.rawRevision')} />
          <DataInspector value={lineage} title={t('res.rawLineage')} />
        </Disclosure>
      </DetailLayout>}
    </Section>
  </div>;
}
