import { Disclosure, KeyValueList, LinkButton, StatusBadge } from '../ui';
import { InspectorPanel } from '../shared/InspectorPanel';
import { Identifier } from '../shared/Identifier';
import { DataInspector } from '../shared/DataInspector';
import { SegmentBar } from '../shared/Charts';
import { numericEntries } from '../shared/chart-data';
import { resourceHash } from '../../api/resource-routes';
import type { DatasetRevision } from '../../api/datasets';
import { t } from '../../i18n';

/** Facts about one dataset version, with the raw records folded away. */
export function DatasetVersionInspector({ revision, onClose }: { revision: DatasetRevision; onClose(): void }) {
  const splits = numericEntries(revision.metadata.split_counts).filter(item => Number.isInteger(item.value) && item.value >= 0);
  const report = revision.metadata.drop_report;
  const reasons = numericEntries(report && typeof report === 'object' ? (report as Record<string, unknown>).drop_reason_counts : undefined);
  return <InspectorPanel title={t('data.version', { number: revision.revision_no })} eyebrow={t('data.datasetVersion')} onClose={onClose} focusOnOpen>
    <div data-ui="actions"><StatusBadge status={revision.state} /><span className="muted">{revision.row_count == null ? t('data.notPrepared') : t('train.form.examples', { count: revision.row_count })}</span></div>
    <KeyValueList items={[
      { label: t('data.published'), value: revision.published_at ? new Date(revision.published_at).toLocaleString() : t('data.notPublished') },
      { label: t('data.sourceRefs'), value: t('data.recorded', { count: revision.source_snapshots.length }) },
    ]} />
    {splits.length ? <SegmentBar data={splits} unit={t('data.unitExamples')} /> : <p className="muted">{t('data.noSplits')}</p>}
    {reasons.length > 0 && <KeyValueList items={reasons.map(item => ({ label: item.label, value: t('data.excluded', { count: item.value }) }))} />}
    <div data-ui="actions">
      <LinkButton variant="primary" href={`#training?dataset_revision=${encodeURIComponent(revision.revision_id)}`}>{t('data.fineTuneWith')}</LinkButton>
      <LinkButton href={resourceHash('dataset-revision', revision.revision_id)}>{t('data.openDatasetVersion')}</LinkButton>
    </div>
    <Disclosure summary={t('models.technical')} variant="quiet"><KeyValueList items={[
      { label: t('data.record'), value: `#${revision.dataset}` },
      { label: t('data.schema'), value: revision.schema_version },
      { label: t('data.versionId'), value: <Identifier value={revision.revision_id} label={t('data.versionId')} display="code" /> },
      { label: t('data.manifestDigest'), value: <Identifier value={revision.manifest_digest} label="Manifest SHA-256" display="code" /> },
      { label: t('data.recipeDigest'), value: <Identifier value={revision.recipe_digest} label="Recipe SHA-256" display="code" /> },
      { label: t('data.manifestArtifact'), value: revision.manifest_artifact ? <Identifier value={revision.manifest_artifact} label={t('data.manifestArtifact')} display="code" /> : t('common.none') },
    ]} /></Disclosure>
    <Disclosure summary={t('data.rawMetadata')} variant="quiet"><DataInspector value={{ metadata: revision.metadata, source_snapshots: revision.source_snapshots }} /></Disclosure>
  </InspectorPanel>;
}
